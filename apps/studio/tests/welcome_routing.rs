use eframe::egui::{Context, RawInput, Rect, pos2};
use pensieve_studio::intent::{DropIntent, DropTarget, classify_drop, preview_drop};
use std::path::PathBuf;

#[test]
fn project_directory_is_authoritative_and_mixed_preview_is_explicit() {
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("demo");
    std::fs::create_dir_all(project.join("photos")).unwrap();
    std::fs::write(project.join("project.json"), b"{}").unwrap();
    assert_eq!(classify_drop(&project), DropTarget::Project);

    let preview = preview_drop([
        PathBuf::from("clip.mp4"),
        project.clone(),
        PathBuf::from("model.ply"),
        PathBuf::from("unknown.bin"),
    ]);
    assert_eq!(preview.intent, DropIntent::Mixed);
    assert!(preview.mixed);
    assert_eq!(preview.accepted.len(), 3);
    assert_eq!(preview.ignored.len(), 2);
    assert_eq!(preview.unsupported.len(), 1);
    assert!(preview.message().contains("DROP_UNSUPPORTED_FORMAT"));
}

#[test]
fn media_route_is_explicitly_phase_two_and_unknown_is_rejected() {
    let root = tempfile::tempdir().unwrap();
    let media = preview_drop([root.path().to_owned()]);
    assert_eq!(media.intent, DropIntent::ConfigureMedia);
    assert!(media.message().contains("Phase 2"));
    assert!(media.message().contains("不会创建任务"));

    let unknown = preview_drop([PathBuf::from("notes.bin")]);
    assert_eq!(unknown.intent, DropIntent::Unsupported);
    assert!(unknown.accepted.is_empty());
    assert_eq!(unknown.unsupported[0].code, "DROP_UNSUPPORTED_FORMAT");
}

#[test]
fn mixed_routes_have_one_dominant_action_and_non_blocking_rejections() {
    let project = PathBuf::from("demo.pensieve");
    let model = PathBuf::from("asset.ply");
    let unknown = PathBuf::from("notes.xyz");
    let preview = preview_drop([project, model.clone(), unknown.clone()]);
    assert_eq!(preview.intent, DropIntent::Mixed);
    assert_eq!(preview.route_intent(), DropIntent::OpenProject);
    assert_eq!(preview.ignored, vec![model]);
    assert_eq!(preview.unsupported[0].path, unknown);
    assert!(preview.message().contains("忽略"));
    assert!(preview.message().contains("拒收"));

    let model_preview = preview_drop([PathBuf::from("asset.ply"), PathBuf::from("notes.xyz")]);
    assert_eq!(model_preview.intent, DropIntent::ImportModel);
    assert_eq!(model_preview.route_intent(), DropIntent::ImportModel);
    assert_eq!(model_preview.accepted.len(), 1);
    assert_eq!(model_preview.unsupported.len(), 1);
}

#[test]
fn job_json_is_rejected_as_a_non_task_input() {
    let preview = preview_drop([PathBuf::from("job.json")]);
    assert_eq!(preview.intent, DropIntent::Unsupported);
    assert!(preview.accepted.is_empty());
    assert_eq!(preview.unsupported.len(), 1);
    assert!(preview.message().contains("job.json"));
}

#[test]
fn welcome_canvas_emits_three_entry_labels_without_native_window() {
    let ctx = Context::default();
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(
                pos2(0., 0.),
                eframe::egui::vec2(960., 640.),
            )),
            ..Default::default()
        },
        |ui| {
            assert_eq!(pensieve_ui::show_welcome(ui, None, false), None);
        },
    );
    output.textures_delta.clear();
    let text = output
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            eframe::egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert!(text.contains("导入 3DGS 模型"));
    assert!(text.contains("照片 / 视频重建"));
    assert!(text.contains("恢复 Pensieve 工程"));
}
