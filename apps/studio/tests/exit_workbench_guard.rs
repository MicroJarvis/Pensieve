//! Frame-level leave-workbench guard coverage on the native Metal renderer.
#![cfg(target_os = "macos")]
#![allow(dead_code)]

#[path = "../src/app.rs"]
mod app;

use app::{Studio, setup};
use eframe::{App, egui, egui_wgpu};
use pensieve_gpu::Source;

struct FrameHarness {
    studio: Studio,
    frame: eframe::Frame,
    ctx: egui::Context,
}

impl FrameHarness {
    fn new() -> Self {
        let source = pollster::block_on(Source::request(egui_wgpu::wgpu::Backends::METAL)).unwrap();
        let owner = pollster::block_on(source.open()).unwrap();
        let config = egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup(&owner),
            ..Default::default()
        };
        let egui_wgpu::WgpuSetup::Existing(_source) = &config.wgpu_setup else {
            panic!("expected Existing Metal setup")
        };
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &config,
            owner.instance(),
            None,
            Default::default(),
        ))
        .unwrap();
        let mut studio = Studio::new(owner, state.renderer.clone()).unwrap();
        studio.input = Some(Default::default());
        let mut frame = eframe::Frame::_new_kittest();
        frame.wgpu_render_state = Some(state);
        let ctx = egui::Context::default();
        pensieve_ui::apply_darkroom_theme(&ctx);
        Self { studio, frame, ctx }
    }

    fn draw(
        &mut self,
        events: &[egui::Event],
        viewport_events: &[egui::ViewportEvent],
    ) -> egui::FullOutput {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 640.),
            )),
            events: events.to_vec(),
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .events
            .extend_from_slice(viewport_events);
        self.studio.raw_input_hook(&self.ctx, &mut input);
        let mut output = self
            .ctx
            .run_ui(input, |ui| self.studio.ui(ui, &mut self.frame));
        output.textures_delta.clear();
        output
    }

    fn label_center(output: &egui::FullOutput, label: &str) -> egui::Pos2 {
        output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.text().contains(label) => {
                    Some(text.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label} in frame output"))
    }

    fn click_label(&mut self, label: &str) -> egui::FullOutput {
        let _ = self.draw(&[], &[]);
        let output = self.draw(&[], &[]);
        let pos = Self::label_center(&output, label);
        self.draw(&[egui::Event::PointerMoved(pos)], &[]);
        self.draw(
            &[egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
            &[],
        );
        self.draw(
            &[egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            &[],
        )
    }

    fn viewport_commands(output: &egui::FullOutput) -> Vec<egui::ViewportCommand> {
        output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|viewport| viewport.commands.clone())
            .unwrap_or_default()
    }
}

#[test]
fn native_metal_close_guard_covers_clean_and_dirty_frames() {
    let mut h = FrameHarness::new();
    let output = h.draw(&[], &[egui::ViewportEvent::Close]);
    let commands = output
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .map(|output| &output.commands)
        .cloned()
        .unwrap_or_default();
    assert!(!commands.contains(&egui::ViewportCommand::CancelClose));
    assert!(h.studio.exit_guard.pending().is_none());
    println!("Metal Native<Studio> frame 1 clean close: no guard modal, no CancelClose");
    h.studio
        .exit_guard
        .request(pensieve_ui::exit::ExitIntent::CloseWindow, true, false);
    let first = h.draw(&[], &[]);
    let second = h.draw(&[], &[]);
    assert!(!first.shapes.is_empty());
    assert!(!second.shapes.is_empty());
    let labels = second
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>();
    for label in [
        "Leave workbench",
        "Save and leave",
        "Discard and leave",
        "Cancel",
    ] {
        assert!(
            labels.iter().any(|text| text.contains(label)),
            "missing {label} in {labels:?}"
        );
    }
    assert!(h.studio.exit_guard.pending().is_some());
    let _ = h.draw(
        &[egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        &[],
    );
    assert!(h.studio.exit_guard.pending().is_none());
    println!(
        "Metal Native<Studio> frames N/N+1: stable modal with Save, Discard and Cancel actions"
    );
    let camera = h.studio.input.as_ref().unwrap().camera();
    let deliveries = h.studio.input.as_ref().unwrap().deliveries.len();

    h.studio
        .exit_guard
        .request(pensieve_ui::exit::ExitIntent::Welcome, true, false);
    let output = h.click_label("Save and leave");
    assert!(h.studio.exit_guard.pending().is_some());
    assert!(FrameHarness::viewport_commands(&output).is_empty());
    assert_eq!(h.studio.input.as_ref().unwrap().camera(), camera);
    assert_eq!(
        h.studio.input.as_ref().unwrap().deliveries.len(),
        deliveries
    );
    println!("Metal Native<Studio> real Save and leave click: disabled save keeps dirty guard");

    let output = h.click_label("Cancel");
    assert!(h.studio.exit_guard.pending().is_none());
    assert!(FrameHarness::viewport_commands(&output).is_empty());
    assert_eq!(h.studio.input.as_ref().unwrap().camera(), camera);
    assert_eq!(
        h.studio.input.as_ref().unwrap().deliveries.len(),
        deliveries
    );
    println!("Metal Native<Studio> real Cancel click: no scene or input penetration");

    h.studio
        .exit_guard
        .request(pensieve_ui::exit::ExitIntent::Welcome, true, true);
    let output = h.click_label("Discard and leave");
    assert!(h.studio.exit_guard.pending().is_none());
    assert!(FrameHarness::viewport_commands(&output).is_empty());
    println!("Metal Native<Studio> active-task real Discard and leave click: task guard clears");

    h.studio
        .exit_guard
        .request(pensieve_ui::exit::ExitIntent::CloseWindow, true, false);
    let output = h.click_label("Discard and leave");
    assert!(h.studio.exit_guard.pending().is_none());
    assert!(FrameHarness::viewport_commands(&output).contains(&egui::ViewportCommand::Close));
    let next = h.draw(&[], &[egui::ViewportEvent::Close]);
    assert!(FrameHarness::viewport_commands(&next).is_empty());
    assert!(h
        .draw(&[], &[])
        .shapes
        .iter()
        .all(|shape| !matches!(&shape.shape, egui::Shape::Text(text) if text.galley.text().contains("Leave workbench"))));
    println!(
        "Metal Native<Studio> CloseWindow + Discard: one Close command and no next-frame re-prompt"
    );
}
