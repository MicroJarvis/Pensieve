//! Unified, side-effect-free intent routing for welcome actions and window drops.
//! The caller owns the actual dialog, task queue, and scene mutation.
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropTarget {
    /// A Pensieve project manifest or a directory containing one.
    Project,
    /// A folder of source photos or a video.
    TrainingWorkspace,
    Sog,
    Ply,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropIntent {
    OpenProject,
    ImportModel,
    ConfigureMedia,
    Unsupported,
    Mixed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropDiagnostic {
    pub code: &'static str,
    pub path: PathBuf,
    pub reason: String,
    pub supported: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropPreview {
    pub intent: DropIntent,
    pub accepted: Vec<PathBuf>,
    pub ignored: Vec<PathBuf>,
    pub unsupported: Vec<DropDiagnostic>,
    pub mixed: bool,
}

impl DropPreview {
    /// Return the route that wins when several supported kinds are dropped.
    /// Projects take precedence over models, and models take precedence over
    /// media. The preview and release path use this same decision.
    pub fn route_intent(&self) -> DropIntent {
        if self
            .accepted
            .iter()
            .any(|path| classify_drop(path) == DropTarget::Project)
        {
            DropIntent::OpenProject
        } else if self
            .accepted
            .iter()
            .any(|path| matches!(classify_drop(path), DropTarget::Ply | DropTarget::Sog))
        {
            DropIntent::ImportModel
        } else if self
            .accepted
            .iter()
            .any(|path| classify_drop(path) == DropTarget::TrainingWorkspace)
        {
            DropIntent::ConfigureMedia
        } else {
            DropIntent::Unsupported
        }
    }

    pub fn message(&self) -> String {
        let primary = match self.route_intent() {
            DropIntent::OpenProject => "松手后打开 Pensieve 工程",
            DropIntent::ImportModel => "松手后导入模型为当前场景新资产",
            DropIntent::ConfigureMedia => {
                "照片/视频重建配置向导尚未接入（Phase 2），松手后不会创建任务"
            }
            DropIntent::Unsupported | DropIntent::Mixed => "不支持的拖放格式",
        };
        let ignored = self
            .ignored
            .iter()
            .filter_map(|path| path_name(path))
            .collect::<Vec<_>>();
        let unsupported = self
            .unsupported
            .iter()
            .filter_map(|item| path_name(&item.path))
            .collect::<Vec<_>>();
        let mut message = primary.to_owned();
        if !ignored.is_empty() {
            message.push_str("；将忽略 ");
            message.push_str(&ignored.join("、"));
        }
        if !unsupported.is_empty() {
            message.push_str("；拒收 ");
            message.push_str(&unsupported.join("、"));
            message.push_str(" (DROP_UNSUPPORTED_FORMAT)");
        }
        message
    }
}

fn path_name(path: &Path) -> Option<String> {
    Some(path.file_name()?.to_string_lossy().into_owned())
}

/// Classify one path. Project manifests are checked before the generic
/// directory case so a project directory can never fall into photo training.
pub fn classify_drop(path: &Path) -> DropTarget {
    if is_project_path(path) {
        return DropTarget::Project;
    }
    if path.is_dir()
        || pensieve_application::pipeline::is_video_path(path)
        || path
            .file_name()
            .is_some_and(|name| name.eq_ignore_ascii_case("job.json") && path.is_file())
    {
        return DropTarget::TrainingWorkspace;
    }
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
    {
        return DropTarget::Sog;
    }
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("ply"))
    {
        return DropTarget::Ply;
    }
    DropTarget::Unsupported
}

fn is_project_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("pensieve"))
        || path
            .file_name()
            .is_some_and(|s| s.eq_ignore_ascii_case("project.json"))
        || (path.is_dir() && path.join("project.json").is_file())
}

fn intent_of(target: DropTarget) -> DropIntent {
    match target {
        DropTarget::Project => DropIntent::OpenProject,
        DropTarget::Ply | DropTarget::Sog => DropIntent::ImportModel,
        DropTarget::TrainingWorkspace => DropIntent::ConfigureMedia,
        DropTarget::Unsupported => DropIntent::Unsupported,
    }
}

/// Build a preview without starting a task or mutating the scene. The route
/// priority is project, model, media, then unsupported. This keeps a project
/// manifest authoritative when a directory also contains ordinary media.
pub fn preview_drop(paths: impl IntoIterator<Item = PathBuf>) -> DropPreview {
    let mut accepted = Vec::new();
    let mut ignored = Vec::new();
    let mut unsupported = Vec::new();
    let mut intents = Vec::new();
    for path in paths {
        let target = classify_drop(&path);
        let intent = intent_of(target);
        intents.push(intent);
        if target == DropTarget::Unsupported {
            unsupported.push(DropDiagnostic {
                code: "DROP_UNSUPPORTED_FORMAT",
                reason: "不支持的格式，支持 .ply、.sog、.pensieve、project.json、照片目录或视频"
                    .to_string(),
                path,
                supported: ".ply,.sog,.pensieve,project.json,photo-directory,video",
            });
        } else {
            accepted.push(path);
        }
    }
    let has_project = intents.contains(&DropIntent::OpenProject);
    let has_model = intents.contains(&DropIntent::ImportModel);
    let has_media = intents.contains(&DropIntent::ConfigureMedia);
    let mixed = [has_project, has_model, has_media]
        .into_iter()
        .filter(|present| *present)
        .count()
        > 1;
    let intent = if has_project {
        DropIntent::OpenProject
    } else if has_model {
        DropIntent::ImportModel
    } else if has_media {
        DropIntent::ConfigureMedia
    } else {
        DropIntent::Unsupported
    };
    if mixed {
        // Keep all recognized entries visible, while marking every item that
        // loses the deterministic route precedence as ignored. They are not
        // silently enqueued here.
        let dominant = if has_project {
            DropIntent::OpenProject
        } else if has_model {
            DropIntent::ImportModel
        } else {
            DropIntent::ConfigureMedia
        };
        for path in &accepted {
            if intent_of(classify_drop(path)) != dominant {
                ignored.push(path.clone());
            }
        }
    }
    DropPreview {
        intent: if mixed { DropIntent::Mixed } else { intent },
        accepted,
        ignored,
        unsupported,
        mixed,
    }
}

pub fn unsupported_drop_message(path: &Path) -> String {
    let name = path
        .file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy();
    format!(
        "DROP_UNSUPPORTED_FORMAT: 不支持的文件 \"{name}\"。请拖入 .ply、.sog、照片文件夹、job.json 或常见视频文件 (.mp4/.mov/.m4v/.mkv/.webm/.avi)。 / Unsupported format."
    )
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn project_manifest_wins_over_directory_and_json_training_rules() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        std::fs::create_dir_all(project.join("photos")).unwrap();
        std::fs::write(project.join("project.json"), b"{}").unwrap();
        assert_eq!(classify_drop(&project), DropTarget::Project);
        assert_eq!(
            classify_drop(&project.join("project.json")),
            DropTarget::Project
        );
        assert_eq!(
            classify_drop(Path::new("job.json")),
            DropTarget::Unsupported
        );
    }

    #[test]
    fn mixed_preview_exposes_precedence_and_unsupported_diagnostic_without_side_effects() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("scene.pensieve");
        let preview = preview_drop([
            project.clone(),
            PathBuf::from("model.ply"),
            PathBuf::from("notes.txt"),
        ]);
        assert_eq!(preview.intent, DropIntent::Mixed);
        assert!(preview.mixed);
        assert_eq!(preview.accepted.len(), 2);
        assert_eq!(preview.ignored, vec![PathBuf::from("model.ply")]);
        assert_eq!(preview.unsupported[0].code, "DROP_UNSUPPORTED_FORMAT");
        assert_eq!(classify_drop(&project), DropTarget::Project);
    }

    #[test]
    fn deterministic_route_keeps_project_authoritative_with_model_and_unknown() {
        let preview = preview_drop([
            PathBuf::from("demo.pensieve"),
            PathBuf::from("asset.ply"),
            PathBuf::from("unknown.xyz"),
        ]);
        assert_eq!(preview.intent, DropIntent::Mixed);
        assert_eq!(preview.route_intent(), DropIntent::OpenProject);
        assert_eq!(preview.ignored, vec![PathBuf::from("asset.ply")]);
        assert_eq!(preview.unsupported.len(), 1);
        assert!(!preview.message().contains("demo.pensieve"));
        assert!(preview.message().contains("打开 Pensieve"));
        assert!(preview.message().contains("unknown.xyz"));
    }

    #[test]
    fn deterministic_route_keeps_model_authoritative_with_unknown() {
        let preview = preview_drop([PathBuf::from("asset.ply"), PathBuf::from("unknown.xyz")]);
        assert_eq!(preview.intent, DropIntent::ImportModel);
        assert_eq!(preview.route_intent(), DropIntent::ImportModel);
        assert!(preview.ignored.is_empty());
        assert_eq!(preview.unsupported.len(), 1);
        assert!(preview.message().contains("导入模型"));
        assert!(preview.message().contains("unknown.xyz"));
    }

    #[test]
    fn unrelated_json_is_rejected_without_media_route() {
        let preview = preview_drop([PathBuf::from("job.json")]);
        assert_eq!(preview.intent, DropIntent::Unsupported);
        assert!(preview.accepted.is_empty());
        assert_eq!(preview.unsupported.len(), 1);
        assert!(preview.message().contains("job.json"));
    }
}
