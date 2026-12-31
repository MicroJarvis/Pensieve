//! Contract checks for the scene transaction boundary.
//!
//! Native Metal frame coverage for the shared Studio fixture remains in
//! `scene_multiselect_menu`. These checks keep the bridge error surface and
//! bilingual scene catalog portable on every host.

#[path = "../src/scene_bridge.rs"]
#[allow(dead_code)]
mod scene_bridge;

#[test]
fn scene_bridge_reports_non_destructive_injected_failure() {
    assert_eq!(
        scene_bridge::SceneBridgeError::InjectedFailure.to_string(),
        "scene transaction publish was rejected"
    );
}

#[test]
fn c4_scene_actions_and_catalog_are_bilingual() {
    use pensieve_ui::{i18n, scene};

    i18n::validate_catalog().unwrap();
    for key in [
        "scene.rename_invalid",
        "scene.rename_protected",
        "scene.drag_ghost",
        "scene.menu.import_model_hint",
    ] {
        assert!(
            i18n::text(key, i18n::Language::Zh).is_some(),
            "missing zh {key}"
        );
        assert!(
            i18n::text(key, i18n::Language::En).is_some(),
            "missing en {key}"
        );
    }
    assert!(scene::menu_enabled(
        scene::MenuAction::ImportModel,
        false,
        false
    ));
    assert!(!scene::menu_enabled(
        scene::MenuAction::ImportModel,
        true,
        false
    ));
}
