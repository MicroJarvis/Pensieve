//! Real Metal Native<Studio> frame-level coverage for scene targets and menus.
//!
//! The fixture is shared with the shell's Metal regression so every assertion
//! runs through Native input routing, egui frames, and the actual wgpu target.
#![cfg(target_os = "macos")]

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

#[test]
fn scene_multiselect_menu_native_metal_frames() {
    use eframe::egui::{Color32, Event, Key, Modifiers, PointerButton, pos2, vec2};
    use pensieve_ui::i18n::{self, Language};
    i18n::validate_catalog().unwrap();
    app::scene_multiselect_metal_frames(|d, model, other, blank| {
        for (language, node, background, count, overview, hint) in [
            (
                Language::Zh,
                [
                    "聚焦",
                    "新建组",
                    "复制",
                    "重命名",
                    "合并所选",
                    "导出所选",
                    "删除  ·  Del",
                ],
                ["新建组", "导入模型", "全部展开", "全部折叠"],
                "已选 2 个节点",
                "场景概览",
                "需选中 2 个及以上高斯模型",
            ),
            (
                Language::En,
                [
                    "Focus",
                    "New group",
                    "Duplicate",
                    "Rename",
                    "Merge selected",
                    "Export selected",
                    "Delete  ·  Del",
                ],
                ["New group", "Import model", "Expand all", "Collapse all"],
                "2 nodes selected",
                "Scene overview",
                "Select at least 2 Gaussian models",
            ),
        ] {
            d.language(language);
            d.click(d.label(model));
            d.click_with(d.label(other), Modifiers::COMMAND);
            d.label(count);
            d.open_menu(d.label(model));
            d.label(count);
            let merge = d.item(node[4]);
            d.draw(vec![Event::PointerMoved(merge)]);
            for _ in 0..8 {
                d.draw(vec![]);
            }
            assert!(!d.has(hint));
            d.press(Key::Escape, false);
            d.click(blank);
            d.draw(vec![]);
            d.label(overview);
            d.open_menu(d.label(model));
            assert!(d.native.app.viewer.selected().is_some());
            for name in node {
                d.item(name);
            }
            assert!(
                d.colors(node[6])
                    .iter()
                    .any(|(_, color)| *color == Color32::from_rgb(252, 165, 165))
            );
            let merge = d.item(node[4]);
            d.draw(vec![Event::PointerMoved(merge)]);
            for _ in 0..8 {
                d.draw(vec![]);
            }
            d.label(hint);
            d.choose(node[4]);
            for (index, collapsed) in [(3, true), (2, false)] {
                d.open_menu(blank);
                for name in background {
                    d.item(name);
                }
                assert!(!d.has(node[6]));
                d.choose(background[index]);
                assert_eq!(d.has(model), !collapsed);
            }
            println!(
                "P0-1 P1-1 {language:?} N+1 {node:?}, #FCA5A5, hover={hint}, {background:?} collapse and expand clicked"
            );
        }
        let p = pos2(640., 400.);
        for button in [PointerButton::Primary, PointerButton::Secondary] {
            let camera = d.native.app.input.as_ref().unwrap().camera();
            d.open_menu(d.label(model));
            let q = p + vec2(60., 30.);
            let pointer = |pos, pressed| Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers: Modifiers::NONE,
            };
            for events in [
                vec![Event::PointerMoved(p)],
                vec![pointer(p, true)],
                vec![Event::PointerMoved(q)],
                vec![pointer(q, false)],
                vec![],
            ] {
                d.draw(events);
                let dispatch = d.native.app.input.as_ref().unwrap();
                assert!(!dispatch.flying());
                assert_eq!(dispatch.camera(), camera);
            }
            assert!(!eframe::egui::Popup::is_any_open(&d.ctx));
        }
        d.open_menu(d.label(model));
        d.click(p);
        assert!(!eframe::egui::Popup::is_any_open(&d.ctx));
        d.open_menu(d.label(model));
        d.press(Key::Escape, false);
        assert!(!eframe::egui::Popup::is_any_open(&d.ctx));
        println!("P0-4 Native outside click, primary and secondary drag, release and Esc consumed");
    });
}
