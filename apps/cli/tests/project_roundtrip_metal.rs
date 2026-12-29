//! One fresh Metal registration per Studio action, real CLI subprocesses.
#![cfg(target_os = "macos")]
#[path = "checkpoint_publish_metal/inputs.rs"]
mod inputs;
use pensieve_brush::BrushViewer;
use pensieve_gpu::{Gpu, Source};
use pensieve_studio::project_actions::{
    Panel,
    egui::{self, Event, Shape},
};
use pollster::block_on;
use serde_json::json;
use std::{env, fs, path::Path, process::Command};

fn observe(p: pensieve_project::save_generation::Progress) -> bool {
    if p.completed_units == 1 && env::var_os("P181_INTERACTIVE").is_some() {
        eprintln!(
            "{}",
            json!({"writing":p.generation,"pid":std::process::id(),"units":p.completed_units})
        );
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).unwrap();
        return line.trim() == "continue";
    }
    true
}
fn studio(file: &Path) {
    let source = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
    let (viewer, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let mut panel = Panel {
        action: fs::read_to_string(file).unwrap(),
        project: env::var("P181_PROJECT").unwrap(),
        ..Default::default()
    };
    let label = pensieve_cli::Action::read(file).unwrap().label();
    let ctx = egui::Context::default();
    let mut frame = |events| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280., 900.),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                assert!(panel.show(ui, &gpu, &viewer, observe));
            },
        );
        out.textures_delta.clear();
        out.shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == label => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap()
    };
    let pos = frame(vec![]);
    eprintln!("Studio Project actions click {label} {pos:?}");
    let button = |pressed| Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame(vec![Event::PointerMoved(pos), button(true), button(false)]);
    drop(viewer);
    let result = pensieve_cli::finish(&gpu, panel.result.expect("action clicked")).unwrap();
    if env::var_os("P181_INTERACTIVE").is_some() && result["status"] == "ok" {
        eprintln!(
            "{}",
            json!({"saved":result["generation"],"pid":std::process::id()})
        );
        std::io::stdin().read_line(&mut String::new()).unwrap();
    }
    println!("STUDIO181 {result}");
}
#[test]
fn project_roundtrip_metal() {
    if let Some(file) = env::var_os("P181_ACTION") {
        return studio(Path::new(&file));
    }
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let data = root.join("inputs");
    fs::create_dir(&data).unwrap();
    let m = inputs::inputs(&data);
    fs::write(data.join("reconstruction.json"), m.to_json().unwrap()).unwrap();
    fs::write(data.join("sampling.json"),json!({"image_scale":1.,"train":inputs::IDS,"validation":[62],"sample_to_image":inputs::IDS}).to_string()).unwrap();
    let mut parts = inputs::model().into_parts();
    if cfg!(feature = "internal-training") {
        parts.2[1] = -9.;
    }
    let initial =
        pensieve_engine::PackedGaussians::from_parts(4, 4, parts.0, parts.1, parts.2).unwrap();
    fs::write(data.join("shape.json"), "[4,4]").unwrap();
    pensieve_io::delivery::encode_bake(
        &initial,
        fs::File::create_new(data.join("gaussians.f32")).unwrap(),
    )
    .unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/roundtrip.py");
    assert!(
        Command::new("python3")
            .args(["-I", "-B", "-u"])
            .arg(script)
            .arg(env!("CARGO_BIN_EXE_pensieve-cli"))
            .arg(env::current_exe().unwrap())
            .arg(root)
            .arg(if cfg!(feature = "internal-training") {
                "internal"
            } else {
                "default"
            })
            .status()
            .unwrap()
            .success()
    );
}
