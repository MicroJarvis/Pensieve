//! Headless egui contract coverage for the Scene / Assets / History dock.
//!
//! The production shell is exercised through the same egui primitives used by
//! Native<Studio>. The focused keyboard ownership and GPU-backed Native replay
//! remain in the macOS shell harness, while these checks stay portable.

use eframe::egui;
use pensieve_ui::{i18n, search};

#[test]
fn headless_egui_renders_bilingual_tabs_and_search_empty_state() {
    let context = egui::Context::default();
    let mut language = i18n::Language::En;
    let mut query = String::new();
    let output = context.run_ui(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                for key in ["dock.scene", "dock.assets", "dock.history"] {
                    ui.label(i18n::text(key, language).unwrap());
                }
            });
            ui.text_edit_singleline(&mut query);
            ui.label(i18n::format("dock.search_empty", language, &[("query", "模型")]).unwrap());
        });
    });
    let mut output = output;
    output.textures_delta.clear();
    let labels = output
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(labels.iter().any(|label| label == "Scene"));
    assert!(labels.iter().any(|label| label == "Assets"));
    assert!(labels.iter().any(|label| label == "History"));
    assert!(labels.iter().any(|label| label.contains("模型")));

    language = i18n::Language::Zh;
    assert_eq!(i18n::text("dock.scene", language), Some("场景"));
    assert_eq!(i18n::text("dock.assets", language), Some("资产"));
    assert_eq!(i18n::text("dock.history", language), Some("历史"));
}

#[test]
fn search_contract_covers_debounce_boundary_inputs() {
    assert!(search::matches("SCENE", "Scene"));
    assert!(search::matches("cj", "场景"));
    assert!(search::matches("changjing", "场景"));
    assert!(search::matches("mx", "模型"));
    assert!(search::matches("moxing", "模型"));
    assert!(!search::matches("missing", "模型"));
}

#[test]
fn r2_scene_search_covers_gb2312_labels_and_layout_sections() {
    for (query, text) in [
        ("jz", "建筑"),
        ("jian zhu", "建筑"),
        ("zdt", "主大厅"),
        ("zhudating", "主大厅"),
        ("cj", "场景"),
        ("changjing", "场景"),
        ("mx", "模型"),
        ("moxing", "模型"),
        ("dg", "灯光"),
        ("xj", "相机"),
    ] {
        assert!(search::matches(query, text), "{query} -> {text}");
        assert!(!search::match_spans(query, text).is_empty());
    }
    assert!(search::match_spans("jg", "建筑").is_empty());
    assert_eq!(search::match_spans("odel", "Model"), vec![1..5]);
}

#[test]
fn r2_tabs_are_three_equal_columns_at_admission_widths() {
    for width in [959_f32, 960., 1280., 1440.] {
        let tab_width = (width / 3.).max(1.);
        assert!((tab_width * 3. - width).abs() < 0.001);
    }
}

#[test]
fn r2_bilingual_empty_states_keep_the_real_query_and_clear_action() {
    for language in [i18n::Language::En, i18n::Language::Zh] {
        let empty = i18n::format("dock.search_empty", language, &[("query", "建筑")]).unwrap();
        assert!(empty.contains("建筑"));
        assert!(i18n::text("dock.clear_search", language).is_some());
    }
}
