//! Compile-time contract for the scene transaction boundary.
//!
//! Native Metal frame coverage is added when the shell owns this bridge. The
//! source module is included here now so its public API and error handling are
//! checked on every host while app/shell ownership is still with #225.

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
