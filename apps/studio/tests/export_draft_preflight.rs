//! The only GPU fixture in this regression is one real Native<Studio> owner.
#![cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

use app::{
    Desktop,
    export::{Session, inspect},
    scene_bridge::TransformSpace,
};
use eframe::egui::{Color32, Event, Id, ImeEvent, Key, Modifiers, PointerButton, Pos2, vec2};
use pensieve_engine::PackedGaussians;
use pensieve_io::{
    ply_export,
    sog::{self, SogVersion},
};
use pensieve_scene::{modifiers, modifiers::Transform};
use pensieve_studio::dialogs::Outcome;
use pensieve_ui::{
    commands::Platform,
    export::{Draft, Format, Scope, Sources, Stats},
    i18n::{self, Language},
    theme,
};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    time::{Duration, Instant},
};

fn scene(points: usize, sh_count: usize) -> Sources {
    Sources {
        scene: Stats { points, sh_count },
        ..Default::default()
    }
}

#[test]
fn ply_parameters_and_read_only_destination_preflight() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut draft = Draft {
        format: Format::Ply,
        path: root.join("asset.PLY").display().to_string(),
        ..Default::default()
    };
    let input = scene(123, 25);
    for axis in ["+Y", "-Y", "+Z"] {
        draft.axis = axis.into();
        for units in ["1", " 0.125 ", "1e-37", "3.4e38"] {
            draft.units = units.into();
            assert!(inspect(&draft, input).errors.is_empty());
        }
    }
    for units in [
        "0", "-0", "-1", "inf", "-inf", "NaN", "1e-50", "1e40", "", "one",
    ] {
        draft.units = units.into();
        assert_eq!(inspect(&draft, input).errors, ["export.bad_units"]);
    }
    for axis in ["+X", "-X", "-Z", "", "Y"] {
        draft.axis = axis.into();
        assert_eq!(
            inspect(&draft, input).errors,
            ["export.bad_axis", "export.bad_units"]
        );
    }
    draft.select_format(Format::SogV3);
    assert!(draft.path.ends_with("asset.sog"));
    assert!(inspect(&draft, input).errors.is_empty());
    assert_eq!(inspect(&draft, scene(0, 1)).errors, ["export.zero"]);
    draft.scope = Scope::Selected;
    assert_eq!(inspect(&draft, input).errors, ["export.no_selection"]);
    draft.scope = Scope::Scene;
    for path in ["", "  ", "\t"] {
        draft.path = path.into();
        assert_eq!(inspect(&draft, input).errors, ["export.empty_path"]);
    }
    for name in ["manual.ply", "wrong.sog.gz", "name", ".sog"] {
        draft.path = name.into();
        assert_eq!(inspect(&draft, input).errors, ["export.bad_extension"]);
    }
    draft.path = "relative.sog".into();
    assert!(inspect(&draft, input).errors.is_empty());
    let blocked = root.join("locked");
    draft.path = blocked.join("asset.sog").display().to_string();
    assert_eq!(inspect(&draft, input).errors, ["export.parent_missing"]);
    assert!(!blocked.exists());
    fs::create_dir(&blocked).unwrap();
    for mode in [0o555, 0o600, 0o000] {
        fs::set_permissions(&blocked, fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(inspect(&draft, input).errors, ["export.not_writable"]);
    }
    fs::set_permissions(&blocked, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(fs::read_dir(&blocked).unwrap().next().is_none());
    fs::write(&draft.path, b"untouched").unwrap();
    fs::set_permissions(&draft.path, fs::Permissions::from_mode(0o444)).unwrap();
    assert_eq!(inspect(&draft, input).errors, ["export.not_writable"]);
    assert_eq!(fs::read(&draft.path).unwrap(), b"untouched");
}

#[test]
fn codec_limits_sh4_and_estimates_follow_scope() {
    let mut draft = Draft {
        format: Format::SogV2,
        path: "asset.sog".into(),
        ..Default::default()
    };
    for k in [1, 4, 9, 16] {
        let max = if k == 1 { sog::MAX_COUNT } else { 65_536 };
        assert_eq!(SogVersion::V2.point_limit(k), max);
        assert!(SogVersion::V2.validate_shape(max, k).is_ok());
        assert!(inspect(&draft, scene(max, k)).errors.is_empty());
        assert!(SogVersion::V2.validate_shape(max + 1, k).is_err());
        assert_eq!(
            inspect(&draft, scene(max + 1, k)).errors,
            ["export.v2_limit"]
        );
    }
    let input = Sources {
        scene: Stats {
            points: 65_537,
            sh_count: 25,
        },
        selected: Stats {
            points: 65_536,
            sh_count: 16,
        },
        current: Stats {
            points: 17,
            sh_count: 4,
        },
        modes: None,
    };
    assert_eq!(
        inspect(&draft, input).errors,
        ["export.v2_sh4", "export.v2_limit"]
    );
    assert_eq!(inspect(&draft, scene(1, 25)).errors, ["export.v2_sh4"]);
    assert_eq!(inspect(&draft, scene(1, 8)).errors, ["export.bad_sh"]);
    draft.scope = Scope::Selected;
    let selected = inspect(&draft, input);
    assert!(selected.errors.is_empty());
    assert_eq!(selected.bytes, SogVersion::V2.estimated_bytes(65_536, 16));
    draft.select_format(Format::SogV3);
    assert_ne!(inspect(&draft, input).bytes, selected.bytes);
    draft.scope = Scope::Scene;
    assert!(inspect(&draft, scene(sog::MAX_COUNT, 25)).errors.is_empty());
    assert_eq!(
        inspect(&draft, scene(sog::MAX_COUNT + 1, 25)).errors,
        ["export.v3_limit"]
    );
    assert!(inspect(&draft, input).errors.is_empty());
    let sog_bytes = inspect(&draft, input).bytes;
    draft.select_format(Format::Ply);
    assert!(inspect(&draft, input).errors.is_empty());
    assert_eq!(inspect(&draft, input).bytes, 65_537 * 4 * (11 + 25 * 3));
    assert!(inspect(&draft, input).bytes > sog_bytes);
    assert_eq!(ply_export::estimated_bytes(usize::MAX, 25), u64::MAX);
    assert_eq!(SogVersion::V3.estimated_bytes(usize::MAX, 25), u64::MAX);
}

#[test]
fn picker_aligns_only_selected_paths() {
    let mut session = Session::default();
    for format in [Format::SogV3, Format::SogV2, Format::Ply] {
        session.draft.select_format(format);
        session.receive(Outcome::Selected("a.b/模型.old".into()));
        assert_eq!(
            session.draft.path,
            format!("a.b/模型.{}", format.extension())
        );
        session.draft.path = "manual.other".into();
        session.receive(Outcome::Cancelled);
        assert_eq!(session.draft.path, "manual.other");
        assert_eq!(session.warning, None);
        session.receive(Outcome::PermissionDenied);
        assert_eq!(session.warning, Some("picker.denied"));
        assert_eq!(session.draft.path, "manual.other");
    }
}

fn button(pos: Pos2, button: PointerButton, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: Modifiers::NONE,
    }
}
fn settle(d: &mut Desktop) {
    d.draw(vec![]);
    d.draw(vec![]);
}
fn wait_export(d: &mut Desktop) {
    let started = Instant::now();
    while d.native.app.export_active() {
        assert!(started.elapsed() < Duration::from_secs(45));
        d.draw(vec![]);
    }
    settle(d);
}
fn draft(d: &Desktop) -> &Draft {
    &d.native.app.export.as_ref().unwrap().draft
}
fn navigation_now(d: &mut Desktop) {
    assert!(d.native.app.export.is_none());
    assert!(d.ctx.memory(|m| m.top_modal_layer().is_none()));
    let before = d.native.app.input.as_ref().unwrap().camera();
    let p = d.native.app.sampled.unwrap().0.center();
    d.draw(vec![
        Event::PointerMoved(p),
        button(p, PointerButton::Primary, true),
    ]);
    assert_eq!(
        d.native.app.input.as_ref().unwrap().capture,
        Some(pensieve_studio::input::Capture::Orbit)
    );
    d.draw(vec![Event::PointerMoved(p + vec2(30., 20.))]);
    d.draw(vec![button(p, PointerButton::Primary, false)]);
    assert_ne!(d.native.app.input.as_ref().unwrap().camera(), before);
    for pressed in [true, false] {
        d.draw(vec![
            Event::PointerMoved(p),
            button(p, PointerButton::Secondary, pressed),
        ]);
        assert_eq!(d.native.app.input.as_ref().unwrap().flying(), pressed);
    }
}
fn isolated(d: &mut Desktop) {
    let before = d.native.app.input.as_ref().unwrap().camera();
    let p = d.label("Entire scene");
    for b in [PointerButton::Primary, PointerButton::Secondary] {
        d.draw(vec![Event::PointerMoved(p), button(p, b, true)]);
        d.draw(vec![Event::PointerMoved(p + vec2(80., 55.))]);
        let input = d.native.app.input.as_ref().unwrap();
        assert!(!input.flying() && input.capture.is_none());
        d.draw(vec![button(p + vec2(80., 55.), b, false)]);
        assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before);
        assert!(d.native.app.export.is_some());
    }
}
fn type_path(d: &mut Desktop, path: &Path) {
    let edit = d.ctx.read_response(Id::new("export.path")).unwrap().rect;
    d.click(edit.center());
    d.draw(vec![Event::Text(path.display().to_string())]);
    settle(d);
    assert_eq!(Path::new(&draft(d).path), path);
}
fn shortcut(d: &mut Desktop, platform: Platform, modifiers: Modifiers) {
    d.native.app.input.as_mut().unwrap().platform = platform;
    d.draw(
        [true, false]
            .map(|pressed| Event::Key {
                key: Key::E,
                physical_key: Some(Key::E),
                pressed,
                repeat: false,
                modifiers,
            })
            .to_vec(),
    );
}

#[test]
fn export_draft_native_metal_frames() {
    i18n::validate_catalog().unwrap();
    app::top_metal_frames(|d, root| {
        for (lang, title) in [(Language::Zh, "导出"), (Language::En, "Export")] {
            d.language(lang);
            settle(d);
            d.check_reason(title, "export.load_first");
            d.click(d.label(title));
            d.press(Key::E, true);
            assert!(d.native.app.export.is_none());
        }
        d.scene_fixture(root);
        let model = d.native.app.viewer.preview().unwrap();
        let original = format!(
            "#{}  {}",
            model.0,
            d.native.app.viewer.project().unwrap().nodes()[&model].name
        );
        let high = pensieve_engine::PackedGaussians::from_parts(
            2,
            25,
            [0., 0., 1., 1., 0., 0., 0., -2., -2., -2.].repeat(2),
            vec![0.01; 150],
            vec![0.; 2],
        )
        .unwrap();
        let path = root.join("high.sog");
        fs::write(&path, sog::encode(&high, Default::default()).unwrap()).unwrap();
        d.drop_model(path);
        settle(d);
        d.click(d.label(&original));
        settle(d);
        let sources = d.native.app.export_sources();
        assert_eq!(
            sources.scene,
            Stats {
                points: 3,
                sh_count: 25
            }
        );
        assert_eq!(
            sources.selected,
            Stats {
                points: 1,
                sh_count: 1
            }
        );
        d.click(d.label("Filter scene"));
        settle(d);
        assert!(d.ctx.text_edit_focused());
        d.press(Key::E, true);
        assert!(d.native.app.export.is_none());
        d.press(Key::Escape, false);
        settle(d);
        d.draw(vec![Event::Ime(ImeEvent::Preedit {
            text: "中".into(),
            active_range_chars: None,
        })]);
        d.press(Key::E, true);
        assert!(d.native.app.export.is_none());
        d.draw(vec![Event::Ime(ImeEvent::Commit(String::new()))]);
        d.main_menu();
        d.press(Key::E, true);
        assert!(d.native.app.export.is_none());
        d.press(Key::Escape, false);
        settle(d);
        d.top_item("Preferences");
        d.press(Key::E, true);
        assert!(d.native.app.export.is_none());
        d.press(Key::Escape, false);
        settle(d);
        let project = root.join("clean.pensieve");
        d.press(Key::S, true);
        d.enter_path(&project, "Save Project");
        d.wait_save();
        assert!(!d.native.app.exit_dirty());
        let before = d.native.app.viewer.project().unwrap().clone();
        let output = root.join("draft.sog");
        let existing = root.join("existing.sog");
        fs::write(&existing, b"preserve").unwrap();
        let context = d.native.app.input.as_ref().unwrap().context.clone();
        let export = d.label("Export");
        assert!(export.x > 1370.);
        assert!(
            d.fills
                .iter()
                .any(|(rect, c)| rect.contains(export) && *c == theme::ACCENT)
        );
        d.dwell(export);
        assert!(
            d.fills
                .iter()
                .any(|(rect, c)| rect.contains(export) && *c == Color32::from_rgb(37, 99, 235))
        );
        d.click(export);
        settle(d);
        d.label("Export 3DGS model");
        d.label("SOG v3   .sog\nRecommended · Ultra-compressed single file");
        d.label("Est. 3 pts · 0.3 KB");
        d.label(i18n::text("export.contract_notice", Language::En).unwrap());
        d.label("Choose an output file.");
        d.dwell(d.label("Confirm draft"));
        assert!(
            d.labels
                .iter()
                .filter(|(s, _)| s == "Choose an output file.")
                .count()
                >= 2
        );
        d.click(d.label("Confirm draft"));
        assert_eq!(draft(d).scope, Scope::Scene);
        isolated(d);
        d.click(d.label("SOG v2   .sog\nLegacy engines · Up to SH3"));
        settle(d);
        let sh4 = i18n::text("export.v2_sh4", Language::En).unwrap();
        d.label(sh4);
        assert_eq!(d.colors(sh4)[0].1, theme::DANGER);
        type_path(d, &output);
        d.click(d.label("Confirm draft"));
        assert!(d.native.app.export.is_some());
        d.click(d.label("Selected models only"));
        settle(d);
        assert_eq!(draft(d).scope, Scope::Selected);
        d.label("Est. 1 pts · < 0.1 KB");
        assert!(!d.has(sh4));
        d.click(d.label("Standard binary PLY   .ply\nDCC interchange / archiving"));
        settle(d);
        d.label("Default extension .ply");
        assert!(draft(d).path.ends_with("draft.ply"));
        d.click(d.label("-Y"));
        assert_eq!(draft(d).axis, "-Y");
        let edit = d.ctx.read_response(Id::new("export.units")).unwrap().rect;
        d.click(edit.center());
        d.press(Key::A, true);
        d.draw(vec![Event::Text("NaN".into())]);
        settle(d);
        d.label(i18n::text("export.bad_units", Language::En).unwrap());
        d.click(d.label("Confirm draft"));
        assert!(d.native.app.export.is_some());
        d.click(d.label("Browse…"));
        settle(d);
        d.label(i18n::text("picker.unavailable", Language::En).unwrap());
        d.no_debug();
        d.click(d.label("Cancel"));
        navigation_now(d);
        assert!(!output.exists() && !output.with_extension("ply").exists());
        shortcut(d, Platform::Mac, Modifiers::MAC_CMD);
        settle(d);
        assert_eq!(draft(d), &Draft::default());
        type_path(d, &existing);
        d.click(d.label("Start export"));
        settle(d);
        d.label("Confirm target overwrite");
        assert_eq!(fs::read(&existing).unwrap(), b"preserve");
        d.press(Key::Escape, false);
        settle(d);
        navigation_now(d);
        assert_eq!(fs::read(&existing).unwrap(), b"preserve");

        shortcut(d, Platform::Mac, Modifiers::MAC_CMD);
        settle(d);
        assert_eq!(draft(d), &Draft::default());
        type_path(d, &existing);
        d.click(d.label("Start export"));
        settle(d);
        d.label("Confirm target overwrite");
        assert_eq!(fs::read(&existing).unwrap(), b"preserve");
        d.click(Pos2::new(30., 500.));
        settle(d);
        navigation_now(d);
        assert_eq!(fs::read(&existing).unwrap(), b"preserve");

        shortcut(d, Platform::Mac, Modifiers::MAC_CMD);
        settle(d);
        assert_eq!(draft(d), &Draft::default());
        type_path(d, &existing);
        d.click(d.label("Start export"));
        settle(d);
        d.label("Confirm target overwrite");
        assert_eq!(fs::read(&existing).unwrap(), b"preserve");
        d.click(d.label("Confirm overwrite"));
        wait_export(d);
        navigation_now(d);
        assert_ne!(fs::read(&existing).unwrap(), b"preserve");
        shortcut(d, Platform::Other, Modifiers::CTRL);
        settle(d);
        type_path(d, &output);
        d.press(Key::Escape, false);
        navigation_now(d);
        d.native.app.input.as_mut().unwrap().platform = Platform::Mac;
        d.press(Key::E, true);
        settle(d);
        type_path(d, &output);
        d.click(d.label("Start export"));
        wait_export(d);
        navigation_now(d);
        assert!(output.exists());
        d.open_menu(d.label(&original));
        d.choose("Export selected");
        settle(d);
        assert_eq!(draft(d).scope, Scope::Selected);
        d.click(d.label("Close"));
        navigation_now(d);
        assert!(output.exists());
        assert_eq!(d.native.app.viewer.project(), Some(&before));
        assert_eq!(d.native.app.viewer.selected(), Some(model));
        assert_eq!(d.native.app.export_sources(), sources);
        let after = &d.native.app.input.as_ref().unwrap().context;
        assert_eq!(
            (after.mode, after.can_undo, after.can_redo),
            (context.mode, context.can_undo, context.can_redo)
        );
        assert!(!d.native.app.exit_dirty());
        d.tool("Clean");
        settle(d);
        d.press(Key::E, true);
        settle(d);
        d.label("Export 3DGS model");
        d.press(Key::Escape, false);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.mode,
            pensieve_ui::commands::Mode::Clean
        );
        assert_eq!(d.native.app.export_sources(), sources);
        d.tool("Inspect");
        settle(d);
        d.click_with(d.label(&original), Modifiers::COMMAND);
        settle(d);
        assert_eq!(d.native.app.export_sources().selected.points, 0);
        d.language(Language::Zh);
        settle(d);
        d.click(d.label("导出"));
        settle(d);
        d.label("导出 3DGS 模型");
        d.label(i18n::text("export.contract_notice", Language::Zh).unwrap());
        d.label("估算 · 3 个点 · 0.3 KB");
        d.click(d.label("仅导出选中模型"));
        assert_eq!(draft(d).scope, Scope::Scene);
        d.label("未选中可导出的模型。");
        d.dwell(d.label("确认草稿"));
        assert!(
            d.labels
                .iter()
                .filter(|(s, _)| s == "请选择目标文件。")
                .count()
                >= 2
        );
        type_path(d, &output.with_extension("ply"));
        d.label(i18n::text("export.bad_extension", Language::Zh).unwrap());
        d.click(d.label("确认草稿"));
        assert!(d.native.app.export.is_some());
        d.click(d.label("SOG v2   .sog\n旧版引擎兼容 · 最高 SH3"));
        settle(d);
        d.label(i18n::text("export.v2_sh4", Language::Zh).unwrap());
        d.no_debug();
        d.press(Key::Escape, false);
        navigation_now(d);
        d.language(Language::En);
        d.size = vec2(959., 640.);
        settle(d);
        d.tool("Navigation");
        settle(d);
        assert!(d.has("Filter scene") && !d.has("Visible"));
        d.tool("Inspector");
        settle(d);
        assert!(!d.has("Filter scene"));
        d.label("Scene overview");
        d.tool("Navigation");
        settle(d);
        d.label("Filter scene");
        assert!(!d.has("Scene overview"));
        d.click(d.label("Export"));
        settle(d);
        d.label("Export 3DGS model");
        d.press(Key::Escape, false);
        navigation_now(d);
        assert!(!d.has("Filter scene"));
        println!(
            "F1 PASS Native<Studio> Metal, bilingual wizard, Dispatcher arbitration, scene/selection SH4 scope, unchanged graph, history, file, mode and first-event navigation"
        );
        f4_freeze_selected_instances(d, root);
    });
}

fn f4_freeze_selected_instances(d: &mut Desktop, root: &Path) {
    let input = root.join("freeze.sog");
    let source = PackedGaussians::from_parts(
        2,
        25,
        [
            0., 0., 1., 1., 0., 0., 0., -2., -2., -2., 2., -1., 0.5, 1., 0., 0., 0., -1., -1.5,
            -2.5,
        ]
        .to_vec(),
        (0..150).map(|value| (value as f32 + 1.) * 0.003).collect(),
        vec![0.; 2],
    )
    .unwrap();
    fs::write(&input, sog::encode(&source, Default::default()).unwrap()).unwrap();
    d.drop_model(input.clone());
    settle(d);

    let first = d.native.app.viewer.preview().unwrap();
    let version = d.native.app.viewer.target(first).unwrap().expected;
    let second = d
        .native
        .app
        .scene_bridge
        .instantiate(&mut d.native.app.viewer, version)
        .unwrap();
    d.native
        .app
        .scene_bridge
        .transform_many(
            &mut d.native.app.viewer,
            [first],
            TransformSpace::World,
            Transform {
                translation: [10., 2., -3.],
                rotation_xyzw: [0., 0., 0.38268343, 0.9238795],
                scale: [2., 3., 4.],
            },
        )
        .unwrap();
    d.native
        .app
        .scene_bridge
        .transform_many(
            &mut d.native.app.viewer,
            [second],
            TransformSpace::World,
            Transform {
                translation: [-5., 1., 6.],
                rotation_xyzw: [0.25881904, 0., 0., 0.9659258],
                scale: [1.5, 2.5, 0.75],
            },
        )
        .unwrap();
    let first_world = d.native.app.viewer.world_matrix(first).unwrap();
    let second_world = d.native.app.viewer.world_matrix(second).unwrap();
    let base = d
        .native
        .app
        .viewer
        .resolve(version)
        .unwrap()
        .points()
        .parameters()
        .clone();
    let first_label = format!("#{}  freeze.sog", first.0);
    let second_label = format!("#{}  freeze.sog", second.0);
    d.size = vec2(1440., 900.);
    settle(d);
    d.click(d.label("Scene"));
    settle(d);
    d.click(d.label(&first_label));
    d.click_with(
        d.label(&second_label),
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    );
    settle(d);
    let sources = d.native.app.export_sources();
    assert_eq!(sources.scene.points, 7);
    assert_eq!(sources.current.points, 2);
    assert_eq!(sources.selected.points, 4);

    d.native.app.mark_scene_saved();
    let cursor = d.native.app.scene_bridge.cursor();
    assert!(!d.native.app.exit_dirty());
    let output = root.join("frozen-selected.sog");
    d.click(d.label("Export"));
    settle(d);
    d.click(d.label("Selected models only"));
    type_path(d, &output);
    d.click(d.label("Start export"));
    assert_eq!(d.native.app.scene_bridge.cursor(), cursor);
    assert!(!d.native.app.exit_dirty());

    // These edits happen after capture. They must affect the live scene
    // while leaving the in-flight export's frozen instance list intact.
    d.native
        .app
        .scene_bridge
        .set_visibility(&mut d.native.app.viewer, second, false)
        .unwrap();
    d.native
        .app
        .scene_bridge
        .rename(&mut d.native.app.viewer, second, "renamed after export")
        .unwrap();
    d.native
        .app
        .scene_bridge
        .transform_many(
            &mut d.native.app.viewer,
            [first],
            TransformSpace::World,
            Transform {
                translation: [99., 98., 97.],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(d.native.app.scene_bridge.cursor() > cursor);
    wait_export(d);

    let actual = sog::read(&output).unwrap().model;
    assert_eq!(actual.len(), 4);
    let mut expected_first = base.clone();
    let mut expected_second = base.clone();
    modifiers::transform_matrix_preview(first_world, &mut expected_first).unwrap();
    modifiers::transform_matrix_preview(second_world, &mut expected_second).unwrap();
    expected_first.append(&expected_second).unwrap();
    assert_eq!(actual.len(), expected_first.len());
    let mut expected_swapped = expected_second.clone();
    let mut first_only = base.clone();
    modifiers::transform_matrix_preview(first_world, &mut first_only).unwrap();
    expected_swapped.append(&first_only).unwrap();
    let matches = |candidate: &PackedGaussians| {
        actual
            .transforms()
            .iter()
            .zip(candidate.transforms())
            .chain(actual.sh().iter().zip(candidate.sh()))
            .all(|(actual, expected)| (actual - expected).abs() < 1e-2)
    };
    assert!(matches(&expected_first) || matches(&expected_swapped));
    println!(
        "F4 Native<Studio> frozen selected instances points={} scene={} current={} selected={} cursor={cursor}",
        actual.len(),
        sources.scene.points,
        sources.current.points,
        sources.selected.points
    );
}
