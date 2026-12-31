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
    app::scene_multiselect_metal_frames();
}
