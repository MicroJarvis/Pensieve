//! The D5 sequence owns exactly one GPU. Read back only the composited
//! offscreen destination. Native viewport textures remain display-only.
#![cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;
use app::Desktop;
use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, Rect, vec2};
use pensieve_studio::{
    input::{Owner, Text},
    preferences::UiPreferences,
};
use pensieve_ui::{
    commands::Mode,
    hud::{Backdrop, Overlays},
    i18n::{self, Language},
};
use pensieve_viewport::ProjectionMode;
use std::{fs, path::Path, time::Duration};

fn settle(d: &mut Desktop) {
    for _ in 0..5 {
        d.draw(vec![]);
    }
    assert!(d.native.app.sampled.is_some());
}
fn state(d: &Desktop) -> Overlays {
    d.native.app.preferences.overlays
}
fn viewport(d: &Desktop) -> Rect {
    d.native.app.sampled.unwrap().0
}
fn trigger(d: &mut Desktop) {
    d.click(d.native.app.hud.rects()[5].unwrap().center());
}
fn button(pos: Pos2, button: PointerButton, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: Modifiers::NONE,
    }
}
fn key(key: Key, pressed: bool) -> Event {
    Event::Key {
        key,
        physical_key: Some(key),
        pressed,
        repeat: false,
        modifiers: Modifiers::NONE,
    }
}
fn export(d: &mut Desktop, root: &Path, stem: &str) -> [Vec<u8>; 2] {
    d.top_item("Legacy direct export");
    d.draw(vec![]);
    let paths = ["ply", "sog"].map(|ext| root.join(format!("{stem}.{ext}")));
    d.native
        .app
        .set_ply_export_path(paths[0].display().to_string());
    d.native
        .app
        .set_sog_export_path(paths[1].display().to_string());
    for label in ["Export PLY", "Export SOG"] {
        d.draw(vec![]);
        d.click(d.label(label));
        let started = std::time::Instant::now();
        while d.native.app.export_active() {
            assert!(started.elapsed().as_secs() < 30, "{label} timed out");
            d.draw(vec![]);
        }
    }
    d.draw(vec![]);
    d.click(d.label("Close"));
    settle(d);
    paths.map(|path| {
        let bytes = fs::read(path).unwrap();
        assert!(!bytes.is_empty());
        bytes
    })
}
fn pixel(rgb: &[u8], width: usize, p: Pos2) -> [u8; 3] {
    let i = (p.y as usize * width + p.x as usize) * 3;
    rgb[i..i + 3].try_into().unwrap()
}
fn backdrops(d: &mut Desktop, root: &Path) {
    let mut frames = vec![];
    let view = viewport(d);
    let width = d.size.x as usize;
    for (i, (backdrop, label)) in Backdrop::ALL
        .into_iter()
        .zip(["Charcoal", "Dark", "Gray", "Checker"])
        .enumerate()
    {
        trigger(d);
        d.click(d.label(label));
        assert!(d.native.app.hud.open());
        assert_eq!(state(d).backdrop, backdrop);
        let active = d.label(label);
        let rgb = d.composite_rgb();
        assert!(
            (-28..=28).any(|x| pixel(&rgb, width, active + vec2(x as f32, -11.)) == [59, 130, 246]),
            "no selected outline {label}"
        );
        trigger(d);
        let expected = state(d);
        let path = root.join("ui.json");
        // The first option is already the default. Persist an actual switch
        // before checking the default on disk too.
        assert_eq!(UiPreferences::load(&path).preferences.overlays, expected);
        d.native.app.hud.clear();
        d.native.app.preferences.overlays = Overlays {
            axes: true,
            grid: true,
            centers: false,
            centers_alpha: 100,
            backdrop: Backdrop::Checker,
        };
        d.native.app.load_preferences(path, &d.ctx);
        settle(d);
        assert_eq!(state(d), expected);
        assert_eq!(d.native.app.hud.overlays, expected);
        let rgb = d.composite_rgb();
        let sample = view.min + vec2(24., 200.);
        let color = pixel(&rgb, width, sample);
        if i < 3 {
            assert_eq!(color, [[18, 19, 21], [9, 9, 11], [42, 45, 52]][i]);
        } else {
            assert_eq!(color, [72; 3]);
            assert_eq!(pixel(&rgb, width, sample + vec2(16., 0.)), [104; 3]);
        }
        println!("D5 composite {label} {color:?} restored={expected:?}");
        frames.push(rgb);
    }
    // Recover transmittance from two real solid renders. The checker must
    // contribute the same fraction to each channel of the very same pixel.
    let mut edges = [0; 2];
    for dx in 1..180 {
        let p = view.center().floor() + vec2(dx as f32, 0.);
        let [_, dark, gray, checker] = std::array::from_fn(|i| pixel(&frames[i], width, p));
        let t = (f32::from(gray[2]) - f32::from(dark[2])) / 41.;
        if (0.42..0.88).contains(&t) {
            let cell =
                (((p.x - view.left()) as usize / 16) + ((p.y - view.top()) as usize / 16)) % 2;
            let bg = [104., 72.][cell];
            for c in 0..3 {
                let expected = f32::from(dark[c]) + t * (bg - [9., 9., 11.][c]);
                assert!(
                    (expected - f32::from(checker[c])).abs() < 4.,
                    "{p} {dark:?} {gray:?} {checker:?} {t}"
                );
            }
            edges[cell] += 1;
        }
    }
    assert!(edges.iter().all(|n| *n > 2), "{edges:?}");
    println!("D5 verified Gaussian partial coverage per checker tone {edges:?}");
}
fn arbitration(d: &mut Desktop) {
    let start = state(d);
    d.click(d.label("Filter scene"));
    d.draw(vec![]);
    assert!(d.ctx.text_edit_focused());
    d.draw(vec![
        key(Key::G, true),
        Event::Text("g".into()),
        key(Key::G, false),
    ]);
    assert!(matches!(
        d.native.app.input.as_ref().unwrap().deliveries[0].owner,
        Owner::Text(Text::Search { .. })
    ));
    assert_eq!(state(d), start);
    d.press(Key::Escape, false);
    d.press(Key::Escape, false);
    settle(d);
    d.click(d.label("#3  shell.ply"));
    d.press(Key::F2, false);
    d.draw(vec![]);
    assert!(d.native.app.scene_draft().is_some());
    d.draw(vec![
        key(Key::G, true),
        Event::Text("g".into()),
        key(Key::G, false),
    ]);
    assert!(d.native.app.scene_draft().unwrap().contains('g'));
    assert_eq!(
        d.native.app.input.as_ref().unwrap().deliveries[0].owner,
        Owner::Text(Text::Rename)
    );
    assert_eq!(state(d), start);
    d.press(Key::Escape, false);
    settle(d);
    d.draw(vec![
        Event::Ime(egui::ImeEvent::Preedit {
            text: "中".into(),
            active_range_chars: None,
        }),
        key(Key::G, true),
        key(Key::G, false),
    ]);
    assert_eq!(
        d.native.app.input.as_ref().unwrap().deliveries[1].owner,
        Owner::Ime
    );
    d.draw(vec![Event::Ime(egui::ImeEvent::Commit(String::new()))]);
    assert_eq!(state(d), start);
    d.main_menu();
    assert!(egui::Popup::is_any_open(&d.ctx));
    d.press(Key::G, false);
    assert_eq!(state(d), start);
    d.press(Key::Escape, false);
    settle(d);
    d.click(d.label("Export"));
    settle(d);
    assert!(d.native.app.export.is_some());
    d.press(Key::G, false);
    assert_eq!(state(d), start);
    d.click(d.label("Close"));
    settle(d);
    trigger(d);
    d.press(Key::G, false);
    assert_eq!(state(d), start);
    d.press(Key::Escape, false);
    assert!(!d.native.app.hud.open());
    println!("D5 G owners search rename IME popup export overlays");
}
fn navigation(d: &mut Desktop) {
    use PointerButton::{Primary, Secondary};
    let p = viewport(d).center();
    for button_kind in [Primary, Secondary] {
        for inside in [true, false] {
            trigger(d);
            let card = d.native.app.hud.rects()[6].unwrap();
            let pos = if inside { card.min + vec2(4., 4.) } else { p };
            let before = d.native.app.input.as_ref().unwrap().camera();
            d.draw(vec![
                Event::PointerMoved(pos),
                button(pos, button_kind, true),
            ]);
            assert_eq!(d.native.app.hud.open(), inside);
            d.draw(vec![
                Event::PointerMoved(p + vec2(55., 37.)),
                Event::Zoom(1.1),
            ]);
            d.draw(vec![button(p, button_kind, false)]);
            let input = d.native.app.input.as_ref().unwrap();
            assert_eq!(input.camera(), before);
            assert!(!input.flying() && input.capture.is_none());
            if inside {
                d.press(Key::Escape, false);
            }
            assert!(!d.native.app.hud.open());
            let old = card.center();
            d.draw(vec![
                Event::PointerMoved(old),
                button(old, button_kind, true),
            ]);
            let input = d.native.app.input.as_ref().unwrap();
            if button_kind == Primary {
                assert_eq!(input.capture, Some(pensieve_studio::input::Capture::Orbit));
            } else {
                assert!(input.flying());
            }
            d.draw(vec![Event::PointerMoved(old + vec2(38., 28.))]);
            d.draw(vec![button(old, button_kind, false)]);
            assert_ne!(d.native.app.input.as_ref().unwrap().camera(), before);
        }
    }
    let mode = d.native.app.hud.rects()[3].unwrap().center();
    d.click(mode + vec2(28., 0.));
    assert!(d.native.app.input.as_ref().unwrap().flying());
    trigger(d);
    d.press(Key::Escape, false);
    assert!(!d.native.app.hud.open());
    assert!(d.native.app.input.as_ref().unwrap().flying());
    d.click(mode - vec2(28., 0.));
    assert!(!d.native.app.input.as_ref().unwrap().flying());
    println!(
        "D5 press/drag/release both buttons inside+outside, old card immediately navigable, explicit Fly retained"
    );
}

fn corners(d: &mut Desktop, root: &Path) {
    d.native.app.interval = Duration::from_secs(15);
    let path = root.join("slow.ply");
    fs::copy(root.join("shell.ply"), &path).unwrap();
    d.start_drop(path);
    d.draw(vec![]);
    std::thread::sleep(Duration::from_millis(240));
    settle(d);
    trigger(d);
    for size in [vec2(1440., 900.), vec2(959., 640.)] {
        d.size = size;
        settle(d);
        let view = viewport(d);
        let rects = d.native.app.hud.rects().map(Option::unwrap);
        let loading = d.native.app.loading_card.unwrap();
        let mut regions = rects.to_vec();
        regions.push(loading);
        println!("D5 {size:?} viewport={view:?} HUD + loading {regions:?}");
        assert!(rects[2].right() <= view.right() - 170.);
        assert!((220. ..=230.).contains(&rects[6].width()) && rects[6].top() > rects[5].bottom());
        for (i, &r) in regions.iter().enumerate() {
            assert!(
                r.is_positive() && view.contains_rect(r),
                "{i} {r:?} {view:?}"
            );
            assert!(
                regions[..i].iter().all(|other| !r.intersects(*other)),
                "{i} {regions:?}"
            );
            if i < 10 && i != 9 {
                assert!(d.native.app.hud.captures(r.center()));
            }
            if i == 0 {
                assert!(d.circles.iter().any(
                    |&(center, radius)| center == r.center() && (31. ..=33.).contains(&radius)
                ));
            } else {
                assert!(
                    d.fills
                        .iter()
                        .any(|(drawn, _)| drawn.expand(1.).contains_rect(r)
                            && r.expand(1.).contains_rect(*drawn)),
                    "{i} {r:?}"
                );
            }
        }
        for (index, label) in [
            (0, "X"),
            (1, "Focus  F · Reset  Home"),
            (2, "Front"),
            (3, "Fly"),
            (4, "Persp"),
            (5, "Overlays ▾"),
            (6, "Ground grid"),
            (7, "Ortho"),
            (8, "Inspect view"),
            (10, "Cancel"),
        ] {
            assert!(
                d.labels
                    .iter()
                    .any(|(s, p)| s == label && regions[index].contains(*p)),
                "{label} {:?}",
                d.labels
            );
        }
        d.snapshot("D5-open");
        if size.x == 1440. {
            // Verify the transformed Area owns its actual global button,
            // while the first outside click belongs only to Overlays.
            let chinese = d.label("Chinese");
            assert!(loading.contains(chinese));
            d.click(chinese);
            assert!(!d.native.app.hud.open());
            assert_eq!(d.native.app.preferences.language, Language::En);
            d.click(chinese);
            settle(d);
            assert_eq!(d.native.app.preferences.language, Language::Zh);
            d.click(d.label("English"));
            settle(d);
            assert_eq!(d.native.app.preferences.language, Language::En);
            trigger(d);
        }
    }
    let cancel = d.label("Cancel");
    d.click(cancel);
    assert!(!d.native.app.hud.open());
    assert!(!d.native.app.load.as_ref().unwrap().progress().cancelling);
    d.click(cancel);
    settle(d);
    let progress = d.native.app.load.as_ref().unwrap().progress();
    assert!(progress.cancelling || progress.result.is_some());
}

#[test]
fn overlays_backdrop_native_metal() {
    app::top_metal_frames(|d, root| {
        assert!(d.native.app.hud.rects().iter().all(Option::is_none));
        assert!(!d.has("Overlays ▾"));
        let file = root.join("ui.json");
        let restart = std::env::var_os("PENSIEVE_D5_RESTART").map(std::path::PathBuf::from);
        if let Some(dir) = &restart
            && dir.join("checker.json").exists()
        {
            for b in Backdrop::ALL {
                let path = dir.join(format!("{}.json", b.id()));
                fs::copy(path, &file).unwrap();
                d.native.app.load_preferences(file.clone(), &d.ctx);
                assert_eq!(
                    state(d),
                    Overlays {
                        grid: true,
                        axes: true,
                        centers: false,
                        centers_alpha: 100,
                        backdrop: b
                    }
                );
                println!("D5 cold restart {:?}", state(d));
            }
        }
        fs::write(
            &file,
            br#"{"language":"en-US","interface_scale":1,"show_tooltips":false}"#,
        )
        .unwrap();
        d.native.app.load_preferences(file.clone(), &d.ctx);
        assert!(!d.native.app.preferences.show_tooltips);
        assert_eq!(state(d), Overlays::default());
        d.scene_fixture(root);
        settle(d);
        d.native.app.mark_scene_saved();
        let before = d.native.app.viewer.project().cloned();
        let history = |d: &Desktop| {
            let bridge = &d.native.app.scene_bridge;
            (
                bridge.cursor(),
                bridge.undo_len(),
                bridge.redo_len(),
                d.native.app.exit_dirty(),
            )
        };
        let model = |d: &Desktop| {
            let viewer = &d.native.app.viewer;
            let version = viewer.target(viewer.preview().unwrap()).unwrap().expected;
            let host = d.native.app.assets.get(version.asset).unwrap();
            let p = host.points().parameters();
            (
                version,
                p.transforms().to_vec(),
                p.sh().to_vec(),
                p.opacity_logits().to_vec(),
                host.points().masks().clone(),
            )
        };
        let original = model(d);
        let baseline = history(d);
        assert!(!baseline.3);
        let bytes = export(d, root, "before");
        arbitration(d);
        d.press(Key::G, false);
        assert!(state(d).grid);
        assert!(!state(d).axes);
        assert_eq!(UiPreferences::load(&file).preferences.overlays, state(d));
        d.press(Key::G, false);
        assert_eq!(state(d), Overlays::default());
        backdrops(d, root);
        navigation(d);
        for (mode, n) in [
            (Mode::Clean, Key::Num2),
            (Mode::Edit, Key::Num3),
            (Mode::Train, Key::Num4),
            (Mode::Animate, Key::Num5),
            (Mode::Inspect, Key::Num1),
        ] {
            d.press(n, false);
            if mode == Mode::Train && pensieve_brush::capabilities().training.is_err() {
                d.draw(vec![]);
                d.label("Train from photos / video");
                d.click(d.label("Close"));
            }
            settle(d);
            assert_eq!(d.native.app.input.as_ref().unwrap().context.mode, mode);
            trigger(d);
            assert!(d.native.app.hud.open());
            trigger(d);
            assert!(!d.native.app.hud.open());
        }
        for language in [Language::Zh, Language::En] {
            d.native.app.preferences.language = language;
            d.native.app.preferences.save(&file).unwrap();
            d.native.app.load_preferences(file.clone(), &d.ctx);
            settle(d);
            trigger(d);
            for key in [
                "hud.overlays",
                "hud.grid",
                "menu.axes",
                "hud.backdrop",
                "hud.charcoal",
                "hud.dark",
                "hud.gray",
                "hud.checker",
                "hud.inspect_view",
            ] {
                assert!(d.has(i18n::text(key, language).unwrap()), "{key}");
            }
            if language == Language::Zh {
                d.snapshot("D5-zh");
            }
            d.no_debug();
            trigger(d);
        }
        for projection in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
            let lens = d.native.app.hud.rects()[4].unwrap().center();
            d.click(
                lens + vec2(
                    if projection == ProjectionMode::Perspective {
                        -28.
                    } else {
                        28.
                    },
                    0.,
                ),
            );
            settle(d);
            assert_eq!(
                d.native.app.sampled_request.as_ref().unwrap().projection(),
                projection
            );
            let guides = |d: &Desktop| {
                let lines = d
                    .lines
                    .iter()
                    .filter(|(_, s)| s.color == egui::Color32::from_white_alpha(55))
                    .count();
                let axes = [[210, 65, 65], [75, 190, 105], [80, 135, 230]].map(|[r, g, b]| {
                    d.lines
                        .iter()
                        .any(|(_, s)| s.color == egui::Color32::from_rgb(r, g, b))
                });
                (lines, axes)
            };
            trigger(d);
            assert_eq!(guides(d), (0, [false; 3]));
            d.click(d.label("Ground grid"));
            assert!(guides(d).0 > 10);
            assert_eq!(guides(d).1, [false; 3]);
            d.click(d.label("Axes"));
            assert_eq!(guides(d).1, [true; 3]);
            for (b, label) in Backdrop::ALL
                .into_iter()
                .zip(["Charcoal", "Dark", "Gray", "Checker"])
            {
                d.click(d.label(label));
                let expected = Overlays {
                    grid: true,
                    axes: true,
                    centers: false,
                    centers_alpha: 100,
                    backdrop: b,
                };
                assert_eq!(state(d), expected);
                assert_eq!(UiPreferences::load(&file).preferences.overlays, expected);
                if let Some(dir) = &restart {
                    fs::copy(&file, dir.join(format!("{}.json", b.id()))).unwrap();
                }
            }
            d.click(d.label("Ground grid"));
            assert_eq!(guides(d), (0, [true; 3]));
            d.click(d.label("Axes"));
            assert_eq!(guides(d), (0, [false; 3]));
            trigger(d);
            println!("D5 {projection:?} independent grid + axes and all four saved backdrops");
        }
        d.press(Key::G, false);
        assert!(state(d).grid);
        let after = export(d, root, "after");
        for i in 0..2 {
            assert!(bytes[i] == after[i]);
        }
        assert_eq!(before, d.native.app.viewer.project().cloned());
        assert_eq!(original, model(d));
        assert_eq!(baseline, history(d));
        println!(
            "D5 identical PLY={} SOG={} history={baseline:?}",
            bytes[0].len(),
            bytes[1].len()
        );
        corners(d, root);
        assert_eq!(baseline, history(d));
        // Also exercise an empty transaction history, not just the unchanged
        // real import entry checked above.
        d.native.app.scene_bridge = Default::default();
        d.press(Key::G, false);
        trigger(d);
        d.click(d.label("Axes"));
        d.click(d.label("Charcoal"));
        trigger(d);
        assert_eq!(history(d), (0, 0, 0, false));
        assert_eq!(model(d), original);
        println!("D5 zero-history baseline 0 undo 0 redo clean");
    });
}
