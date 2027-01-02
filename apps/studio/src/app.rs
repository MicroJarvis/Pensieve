//! Private native assembly. No RenderState, app creator or paint jobs escape.
use eframe::{egui, egui_wgpu, wgpu};
#[cfg(test)]
use pensieve_application::viewer::SceneNodeId;
use pensieve_application::{
    export::{DestinationIdentity, Source},
    loading::Load,
    save_generation::{Candidate, Recovery, SaveMonitor, Source as SaveSource, Stamp},
    scheduling::{Scheduler, Work},
    viewer::{
        AssetAction, AssetCard, AssetState, MergeHistory, NodeKind, PersistedAsset, Target, Viewer,
    },
};
use pensieve_brush::{BrushPly, BrushViewer, Preview};
use pensieve_core::AssetId;
use pensieve_editor::{EditCommandHistory, EditCommandTarget};
#[cfg(test)]
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{AllocationKind, Budget, Gpu, Handles};
use pensieve_ui::exit::{ExitAction, ExitIntent, GuardDecision, SaveAvailability};
use pensieve_viewport::{DoubleBuffer, ModelRequest, Navigation, ReadFrame};
use std::collections::VecDeque;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
#[cfg(test)]
use std::sync::{Mutex, OnceLock};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[path = "existing.rs"]
mod existing;
#[path = "export.rs"]
pub(crate) mod export;
#[path = "intent.rs"]
pub mod intent;
#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod macos;
#[path = "photos.rs"]
mod photos;
#[path = "preview.rs"]
#[allow(clippy::duplicate_mod)]
mod preview;
#[path = "scene_bridge.rs"]
pub(crate) mod scene_bridge;
#[path = "shell.rs"]
mod shell;
#[path = "targets.rs"]
mod targets;
// The standalone Metal integration target imports app.rs directly. Keep its
// local module while lib.rs exports the same API for normal Studio builds.
#[allow(clippy::duplicate_mod)]
#[path = "telemetry.rs"]
pub(crate) mod telemetry;
#[path = "training.rs"]
mod training;
pub(crate) use existing::setup;

pub(crate) use self::intent::{DropTarget, classify_drop, unsupported_drop_message};

#[cfg(all(test, target_os = "macos"))]
pub(crate) use shell::tests::Desktop;

#[cfg(all(test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) fn scene_multiselect_metal_frames(
    check: impl FnOnce(&mut Desktop, &str, &str, egui::Pos2),
) {
    shell::tests::exercise_scene_multiselect(check);
}

#[cfg(all(test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) fn top_metal_frames(check: impl FnOnce(&mut shell::tests::Desktop, &Path)) {
    shell::tests::exercise_top(check);
}

fn preview_hover(paths: Vec<PathBuf>) -> Option<intent::DropPreview> {
    (!paths.is_empty()).then(|| intent::preview_drop(paths))
}

fn drop_blocked_state(blockers: [bool; 8]) -> bool {
    blockers.into_iter().any(|blocked| blocked)
}

fn pointer_event_position(event: &egui::Event) -> Option<egui::Pos2> {
    match event {
        egui::Event::PointerMoved(pos) => Some(*pos),
        egui::Event::PointerButton { pos, .. } => Some(*pos),
        egui::Event::Touch { pos, .. } => Some(*pos),
        _ => None,
    }
}

fn take_floating_events(
    input: &mut egui::RawInput,
    floating_rect: Option<egui::Rect>,
) -> Vec<egui::Event> {
    let Some(rect) = floating_rect else {
        return Vec::new();
    };
    let mut floating = Vec::new();
    input.events.retain(|event| {
        if pointer_event_position(event).is_some_and(|pos| rect.contains(pos)) {
            floating.push(event.clone());
            false
        } else {
            true
        }
    });
    floating
}

fn restore_floating_events(input: &mut egui::RawInput, floating: Vec<egui::Event>) {
    input.events.extend(floating);
}

#[derive(Clone, Debug)]
struct BudgetRecoveryState {
    requested: u64,
    available: u64,
    limit: u64,
    resource: &'static str,
    stage: pensieve_application::loading::Stage,
    source: PathBuf,
    target: Option<Target>,
    visible: bool,
    retry_locked: bool,
    photo_training: bool,
    custom_budget: String,
    released_bytes: Option<u64>,
    status: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetRecoveryAction {
    None,
    Close,
    Reclaim,
    Raise(Budget),
    Retry,
}

fn take_hud_events(input: &mut egui::RawInput, hud: &pensieve_ui::hud::Hud) -> Vec<egui::Event> {
    let mut captured = Vec::new();
    input.events.retain(|event| {
        let position = pointer_event_position(event);
        let inside = position.is_some_and(|pos| hud.captures(pos));
        if inside {
            captured.push(event.clone());
            false
        } else {
            true
        }
    });
    captured
}

fn take_popup_events(
    ctx: &egui::Context,
    input: &mut egui::RawInput,
    buttons: &mut Vec<egui::PointerButton>,
    top: Option<egui::Rect>,
) -> Vec<egui::Event> {
    use egui::{Event, Key, Popup};
    let mut scene = top.or_else(|| pensieve_ui::scene::menu_rect(ctx));
    if !Popup::is_any_open(ctx) && buttons.is_empty() {
        return Vec::new();
    }
    let mut captured = Vec::new();
    input.events.retain(|event| {
        match event {
            // Dismiss on the outside press. egui's any_click does not fire
            // after a drag. Keep ownership through the matching release.
            Event::PointerButton {
                pos,
                button,
                pressed,
                ..
            } => {
                if *pressed && scene.is_some_and(|rect| !rect.contains(*pos)) {
                    Popup::close_all(ctx);
                    scene = None;
                    buttons.push(*button);
                    return false;
                }
                if !buttons.is_empty() {
                    if *pressed {
                        buttons.push(*button);
                    } else {
                        buttons.retain(|b| b != button);
                    }
                    return false;
                }
            }
            Event::Key {
                key: Key::ArrowDown | Key::ArrowUp | Key::Enter,
                ..
            } if top.is_some() => {}
            Event::Key {
                key: Key::Escape, ..
            } if scene.is_some() => {
                Popup::close_all(ctx);
                return false;
            }
            Event::PointerGone | Event::WindowFocused(false) => {
                buttons.clear();
                return true;
            }
            Event::PointerMoved(_)
            | Event::MouseMoved(_)
            | Event::Touch { .. }
            | Event::MouseWheel { .. }
            | Event::Zoom(_)
            | Event::Key {
                key: Key::Escape, ..
            } => {}
            _ => return true,
        }
        captured.push(event.clone());
        false
    });
    if !input.focused {
        buttons.clear();
    }
    captured
}

// Always install Existing here. No caller can pass a pre-mixed setup through
// NativeOptions or supply the CreationContext from which the renderer comes.
pub(crate) fn launch<A: eframe::App + 'static>(
    mut options: eframe::NativeOptions,
    owner: Handles,
    wrap: impl FnOnce(Studio) -> A,
) -> eframe::Result {
    options.wgpu_options.wgpu_setup = setup(&owner);
    #[cfg(target_os = "macos")]
    let presses = macos::Presses::default();
    #[cfg(target_os = "macos")]
    let pending = presses.clone();
    let creator: eframe::AppCreator<'_> = Box::new(move |cc| {
        let state = cc
            .wgpu_render_state
            .as_ref()
            .ok_or("eframe requires wgpu")?;
        // Diagnostic only. The provenance is the closed Existing setup above,
        // never equality of local IDs or an import from the public state.
        if state.instance != *owner.instance()
            || state.adapter != *owner.adapter()
            || state.device != *owner.device()
            || state.queue != *owner.queue()
        {
            return Err("unexpected eframe setup".into());
        }
        owner.record("eframe RenderState Existing");
        eprintln!("eframe format={:?}", state.target_format);
        let renderer = state.renderer.clone();
        pensieve_ui::apply_darkroom_theme(&cc.egui_ctx);
        let mut studio = Studio::new(owner.clone(), renderer.clone())?;
        if let Some(path) = pensieve_studio::preferences::user_preferences() {
            studio.load_preferences(path, &cc.egui_ctx);
        }
        let native = Native::new(owner, renderer, wrap(studio));
        #[cfg(target_os = "macos")]
        let native = Native {
            presses: pending,
            ..native
        };
        Ok(Box::new(native))
    });
    #[cfg(target_os = "macos")]
    return macos::run(options, creator, presses);
    #[cfg(not(target_os = "macos"))]
    eframe::run_native("Pensieve", options, creator)
}

type Renderer = Arc<egui::epaint::mutex::RwLock<egui_wgpu::Renderer>>;
type WorldBounds = ([f64; 3], [f64; 3]);

use pensieve_editor::document::{Document, Instance, Kind, Node, ReplaceReport, Scene};
use pensieve_project::{
    GaussianAsset, MediaKind, Project, ProjectError, Run, Workflow, Workspace,
    checkpoint::LoadedCheckpoint,
};
use pensieve_scene::{
    InstanceState, LocalTransform, NodeKind as SceneNodeKind, Project as SceneProject, SceneId,
    SceneNode,
};
use pensieve_ui::chrome::ProjectStatus;
use std::path::Path;

struct Mounted {
    path: PathBuf,
    metadata: pensieve_project::Metadata,
    // Keep the actual OS lock (or reader pin) until close or transfer to the writer.
    lease: Option<Arc<Project>>,
    reader: bool,
    // A disk workspace may contain editor history, datasets or runs which the
    // model viewer cannot reconstruct. Never overwrite it with a viewer snapshot.
    external: bool,
    catalog: Option<Result<Vec<AssetCard>, ProjectError>>,
    workspace: Option<Workspace>,
}

/// A run row is a verified metadata view.  It never owns a trainer or a
/// checkpoint payload, which keeps the default dark-room shell read-only while
/// the user inspects lineage and checkpoint health.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RunCard {
    pub id: String,
    pub branch: String,
    pub parent: Option<String>,
    pub checkpoints: Vec<u32>,
    pub damaged_checkpoints: Vec<u32>,
    pub damaged: bool,
    pub archived: bool,
    pub exact_resume: bool,
}

struct RunCardsCache {
    project_id: String,
    revision: i64,
    cards: Option<Vec<RunCard>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReleasedAsset {
    pub version: pensieve_scene::PointVersion,
    pub name: String,
    pub points: usize,
    pub sh_degree: usize,
    pub bytes: u64,
    pub parent: Option<pensieve_scene::PointVersion>,
    pub sources: Vec<pensieve_scene::PointVersion>,
    pub source: Option<PathBuf>,
}

impl Mounted {
    /// Read a verified disk catalog once per mounted generation. These versions
    /// have no Viewer binding until GPU remount support is available.
    fn disk_cards(project: &Project) -> Result<Vec<AssetCard>, ProjectError> {
        let workspace = project.load_scene()?;
        let mut names = std::collections::BTreeMap::new();
        if let Some(ws) = &workspace {
            for node in &ws.document.live().scene().nodes {
                if let Some(instance) = node.instance() {
                    let entry = names.entry(instance.version).or_insert((&node.name, 0));
                    entry.1 += 1;
                }
            }
        }
        project
            .gaussian_versions()?
            .into_iter()
            .map(|version| {
                let lineage = project.gaussian_asset(version)?.index.lineage;
                let (name, instances) = names.get(&version).map_or_else(
                    || {
                        (
                            format!(
                                "gaussian-{}-{}-{}",
                                version.asset.0, version.topology, version.data
                            ),
                            0,
                        )
                    },
                    |(name, count)| ((*name).clone(), *count),
                );
                let stored;
                let points = match workspace
                    .as_ref()
                    .and_then(|ws| ws.document.points(version).ok())
                {
                    Some(points) => points,
                    None => {
                        stored = project.gaussian_asset(version)?;
                        &stored.points
                    }
                };
                let p = points.parameters();
                let sources = if lineage.sources.is_empty() {
                    lineage.parent_version.into_iter().collect()
                } else {
                    lineage
                        .sources
                        .into_iter()
                        .map(|source| source.version)
                        .collect()
                };
                Ok(AssetCard {
                    version,
                    name,
                    instances,
                    points: p.len(),
                    sh_degree: p.sh_count().isqrt() - 1,
                    bytes: (p.len() * (11 + 3 * p.sh_count()) * 4) as u64,
                    state: AssetState::Metadata,
                    parent: lineage.parent_version,
                    sources,
                    source: None,
                })
            })
            .collect()
    }

    fn from_open(
        path: PathBuf,
        lease: Project,
        workspace: Option<Workspace>,
        reader: bool,
    ) -> Result<Self, ProjectError> {
        if lease.metadata().format_version != pensieve_project::FORMAT_VERSION {
            return Err(ProjectError::UnsupportedVersion(
                lease.metadata().format_version,
            ));
        }
        let assembled = workspace
            .as_ref()
            .map(|workspace| {
                workspace
                    .document
                    .live()
                    .scene()
                    .versions()
                    .collect::<std::collections::BTreeSet<_>>()
            })
            .unwrap_or_default();
        let external = !lease.dataset_ids()?.is_empty()
            || !lease.run_ids()?.is_empty()
            || workspace
                .as_ref()
                .is_some_and(|workspace| workspace.workflow.dataset.is_some())
            || lease
                .gaussian_versions()?
                .into_iter()
                .any(|version| !assembled.contains(&version));
        Ok(Self {
            path,
            metadata: lease.metadata().clone(),
            lease: Some(Arc::new(lease)),
            reader,
            external,
            catalog: None,
            workspace,
        })
    }

    fn open(path: PathBuf) -> Result<Self, ProjectError> {
        let (lease, workspace) = Project::open_workspace(&path)?;
        Self::from_open(path, lease, workspace, false)
    }

    fn open_read_only(path: PathBuf) -> Result<Self, ProjectError> {
        let (lease, workspace) = Project::open_workspace_read_only(&path)?;
        Self::from_open(path, lease, workspace, true)
    }
}

#[derive(Default)]
struct ProjectState {
    mounted: Option<Mounted>,
    untitled: bool,
    source: Option<PathBuf>,
    saved: Option<Scene>,
    announced: bool,
    saving: Option<std::thread::JoinHandle<Result<SaveResult, ProjectError>>>,
    failure: Option<&'static str>,
    save_serial: u64,
    save_cancel: Option<Arc<AtomicBool>>,
    save_monitor: Option<SaveMonitor<SaveProgress>>,
    save_progress: Option<SaveProgress>,
    save_source: Option<SaveSource>,
    autosave_scene: Option<Scene>,
    autosave_last: Option<Instant>,
    committed_generation: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SavePhase {
    Staging,
    Committing,
    Published,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SaveProgress {
    phase: SavePhase,
    completed_units: usize,
    total_units: usize,
}

struct SaveResult {
    mounted: Mounted,
    scene: Scene,
    /// A published generation is the only receipt allowed to clear its
    /// matching frozen scene. Save As has no prior generation and uses zero.
    generation: i64,
    serial: u64,
    source: SaveSource,
}

#[derive(Clone)]
struct RecoveryPrompt {
    path: PathBuf,
    candidates: Vec<Candidate>,
    read_only: bool,
}

struct BusyPrompt {
    path: PathBuf,
}

struct MediaPrompt {
    missing: usize,
}

#[derive(Clone)]
struct MediaDatasetState {
    id: String,
    root: PathBuf,
    mappings: std::collections::BTreeMap<(u64, MediaKind), String>,
}

struct MediaReconnectCommand {
    before: Vec<MediaDatasetState>,
    after: Vec<MediaDatasetState>,
}

// Immutable host versions stay pinned for the duration of the background write.
// Selection and camera motion are deliberately outside the document comparison.
struct FrozenScene {
    scene: Scene,
    assets: Vec<Arc<pensieve_gpu::HostPoints>>,
    document_snapshot: Option<Document>,
    source_path: Option<PathBuf>,
}

impl FrozenScene {
    fn document(&self) -> Result<Document, ProjectError> {
        if let Some(document) = &self.document_snapshot {
            return Ok(document.clone());
        }
        let points = self
            .assets
            .iter()
            .map(|host| {
                host.points()
                    .snapshot_at(host.points().version())
                    .map_err(|_| ProjectError::Invalid("Gaussian asset history missing"))
                    .and_then(|snapshot| {
                        pensieve_scene::AssetPoints::restore(snapshot)
                            .map(Arc::new)
                            .map_err(|_| ProjectError::Invalid("Gaussian asset snapshot invalid"))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Document::new(self.scene.clone(), points).map_err(ProjectError::Invalid)
    }

    fn write_missing_assets(&self, project: &mut Project) -> Result<(), ProjectError> {
        let mut versions = project.gaussian_versions()?;
        for host in &self.assets {
            let version = host.points().version();
            if versions.contains(&version) {
                continue;
            }
            let parent_version = versions
                .iter()
                .copied()
                .filter(|candidate| {
                    candidate.asset == version.asset && candidate.data < version.data
                })
                .max_by_key(|candidate| candidate.data);
            project.save_gaussian_asset(
                host.points(),
                pensieve_project::AssetLineage {
                    parent_version,
                    sources: Vec::new(),
                },
                65_536,
            )?;
            versions.push(version);
        }
        Ok(())
    }

    fn create(
        &self,
        path: &Path,
        original: Option<&Project>,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Project, ProjectError> {
        let check_cancel = || {
            cancel
                .load(Ordering::Acquire)
                .then_some(ProjectError::Invalid("save cancelled"))
        };
        if let Some(error) = check_cancel() {
            return Err(error);
        }
        let id = format!(
            "studio-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or(ProjectError::Invalid("name"))?;
        let parent = path
            .parent()
            .ok_or(ProjectError::Invalid("save-as parent"))?;
        let temporary = parent.join(format!(
            ".pensieve-save-as-{}-{}.pensieve",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let created = match self.create_copy(&temporary, name, original, cancel, &id) {
            Ok(project) => project,
            Err(error) => {
                let _ = std::fs::remove_dir_all(&temporary);
                return Err(error);
            }
        };
        drop(created);
        if let Some(error) = check_cancel() {
            let _ = std::fs::remove_dir_all(&temporary);
            return Err(error);
        }
        if path.exists() {
            Project::replace_staged(&temporary, path)?;
        } else if let Err(error) = std::fs::rename(&temporary, path) {
            let _ = std::fs::remove_dir_all(&temporary);
            return Err(error.into());
        }
        std::fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(ProjectError::PublishedSyncFailed)?;
        Project::open(path)
    }

    fn create_copy(
        &self,
        path: &Path,
        name: &str,
        original: Option<&Project>,
        cancel: &Arc<AtomicBool>,
        id: &str,
    ) -> Result<Project, ProjectError> {
        if cancel.load(Ordering::Acquire) {
            return Err(ProjectError::Invalid("save cancelled"));
        }
        let mut project =
            if let (Some(_source), Some(source_path)) = (original, self.source_path.as_deref()) {
                let mut copy = Project::restore(source_path, path)?;
                // Restore retains the source identity and name.  Save As owns a
                // fresh project identity while preserving all datasets, runs,
                // history and assets copied from the source tree.
                copy.rename(name)?;
                copy
            } else {
                Project::create(path, id, name)?
            };
        if cancel.load(Ordering::Acquire) {
            return Err(ProjectError::Invalid("save cancelled"));
        }
        if original.is_some() {
            self.write_missing_assets(&mut project)?;
            let workflow = original
                .and_then(|source| source.load_scene().ok().flatten())
                .map_or_else(Workflow::default, |workspace| workspace.workflow);
            if cancel.load(Ordering::Acquire) {
                return Err(ProjectError::Invalid("save cancelled"));
            }
            project.save_scene(&self.document()?, &workflow)?;
        } else {
            self.write_missing_assets(&mut project)?;
            project.save_scene(&self.document()?, &Workflow::default())?;
        }
        Ok(project)
    }

    fn publish(
        &self,
        project: Project,
        external: bool,
        save_source: SaveSource,
        cancel: Arc<AtomicBool>,
        monitor: SaveMonitor<SaveProgress>,
        mut report: impl FnMut(SaveProgress) -> bool + Send + 'static,
    ) -> Result<i64, ProjectError> {
        let existing_versions = project.gaussian_versions()?;
        let workflow = if external {
            project
                .load_scene()?
                .map_or_else(Workflow::default, |workspace| workspace.workflow)
        } else {
            Workflow::default()
        };
        let doc = self.document()?;
        let mut writer = project.into_save_session(doc, workflow)?;
        for host in &self.assets {
            let version = host.points().version();
            if existing_versions.contains(&version) {
                continue;
            }
            let points = pensieve_scene::AssetPoints::restore(
                host.points()
                    .snapshot_at(version)
                    .map_err(|_| ProjectError::Invalid("Gaussian asset history missing"))?,
            )
            .map_err(|_| ProjectError::Invalid("Gaussian asset snapshot invalid"))?;
            let parent_version = existing_versions
                .iter()
                .copied()
                .filter(|candidate| {
                    candidate.asset == version.asset && candidate.data < version.data
                })
                .max_by_key(|candidate| candidate.data);
            writer.queue_asset(
                Arc::new(points),
                pensieve_project::AssetLineage {
                    parent_version,
                    sources: Vec::new(),
                },
                65_536,
            )?;
        }
        let initial = SaveProgress {
            phase: SavePhase::Staging,
            completed_units: 0,
            total_units: 0,
        };
        if !report(initial) {
            writer.cancel();
            return Err(ProjectError::Invalid("save cancelled"));
        }
        let worker_cancel = cancel.clone();
        if let Err(error) = writer.start(32, move |progress| {
            let completed_units = progress.completed_units;
            let reported = report(SaveProgress {
                phase: SavePhase::Staging,
                completed_units,
                total_units: 0,
            });
            reported && !worker_cancel.load(Ordering::Acquire)
        }) {
            writer.cancel();
            return Err(error);
        }
        if cancel.load(Ordering::Acquire) {
            writer.cancel();
            return Err(ProjectError::Invalid("save cancelled"));
        }
        while !writer.is_finished() {
            if cancel.load(Ordering::Acquire) {
                writer.cancel();
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if cancel.load(Ordering::Acquire) {
            writer.cancel();
        }
        let receipt = writer.finish()?;
        if cancel.load(Ordering::Acquire) {
            return Err(ProjectError::Invalid("save cancelled"));
        }
        let generation = receipt.progress.generation;
        monitor.report(SaveProgress {
            phase: SavePhase::Committing,
            completed_units: 1,
            total_units: 1,
        });
        writer.publish_stamped(
            &receipt,
            Some(Stamp {
                source: save_source,
                unix_ms: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64,
            }),
            |_, _| Ok(()),
        )?;
        monitor.report(SaveProgress {
            phase: SavePhase::Published,
            completed_units: 1,
            total_units: 1,
        });
        Ok(generation)
    }
}

impl Studio {
    #[allow(clippy::type_complexity)]
    fn scene_graph(
        scene: &Scene,
        asset_names: &std::collections::BTreeMap<AssetId, String>,
    ) -> Result<
        (
            SceneProject,
            Option<pensieve_application::viewer::SceneNodeId>,
            Option<pensieve_application::viewer::SceneNodeId>,
            std::collections::BTreeSet<pensieve_application::viewer::SceneNodeId>,
            std::collections::BTreeMap<pensieve_application::viewer::SceneNodeId, String>,
            std::collections::BTreeMap<pensieve_application::viewer::SceneNodeId, LocalTransform>,
            u64,
        ),
        ProjectError,
    > {
        let mut graph = SceneProject::new(SceneId(scene.id));
        let mut hidden = std::collections::BTreeSet::new();
        let mut names = std::collections::BTreeMap::new();
        let mut transforms = std::collections::BTreeMap::new();
        let mut next_node = 3;
        for (&asset, name) in asset_names {
            graph
                .add_asset(asset, name.clone())
                .map_err(|_| ProjectError::Invalid("duplicate persisted asset"))?;
        }
        for node in &scene.nodes {
            let id = pensieve_application::viewer::SceneNodeId(node.id);
            next_node = next_node.max(node.id.saturating_add(1));
            let parent = node.parent.map(pensieve_application::viewer::SceneNodeId);
            let kind = match &node.kind {
                Kind::Group => SceneNodeKind::Group,
                Kind::Instance(instance) => {
                    if !asset_names.contains_key(&instance.version.asset) {
                        return Err(ProjectError::Invalid(
                            "scene references missing Gaussian asset",
                        ));
                    }
                    SceneNodeKind::Instance(instance.version.asset)
                }
                Kind::Camera(_) | Kind::CropVolume => {
                    return Err(ProjectError::Invalid("unsupported persisted scene node"));
                }
            };
            graph
                .add_node(
                    id,
                    SceneNode {
                        name: node.name.clone(),
                        parent,
                        kind,
                    },
                )
                .map_err(|_| ProjectError::Invalid("invalid persisted scene graph"))?;
            names.insert(id, node.name.clone());
            let local = LocalTransform::from_trs(
                node.local.translation,
                node.local.rotation_xyzw,
                node.local.scale,
            )
            .ok_or(ProjectError::Invalid("invalid persisted node transform"))?;
            if kind == SceneNodeKind::Group {
                transforms.insert(id, local);
                if !node.visible {
                    hidden.insert(id);
                }
            } else if let Kind::Instance(instance) = &node.kind {
                graph
                    .set_instance(
                        id,
                        InstanceState {
                            local,
                            visible: node.visible,
                            tint: instance.tint,
                            opacity: instance.opacity,
                        },
                    )
                    .map_err(|_| ProjectError::Invalid("invalid persisted instance"))?;
            }
        }
        Ok((
            graph,
            scene
                .selected
                .map(pensieve_application::viewer::SceneNodeId),
            scene.preview.map(pensieve_application::viewer::SceneNodeId),
            hidden,
            names,
            transforms,
            next_node,
        ))
    }

    fn upload_persisted_snapshot(
        &self,
        version: pensieve_application::viewer::PointVersion,
        snapshot: pensieve_scene::PointSnapshot,
    ) -> Result<(), ProjectError> {
        let points = snapshot.parameters();
        if points.is_empty() {
            return Err(ProjectError::Invalid("empty Gaussian asset"));
        }
        let batch = points.len().min(65_536);
        let mut upload = self
            .assets
            .begin(version.asset, points.len(), points.sh_count(), batch)
            .map_err(|_| ProjectError::Invalid("GPU asset admission failed"))?;
        for start in (0..points.len()).step_by(batch) {
            let end = (start + batch).min(points.len());
            let rows = points
                .gather(&(start..end).collect::<Vec<_>>())
                .map_err(|_| ProjectError::Invalid("Gaussian asset copy failed"))?;
            upload
                .write(&rows, || {})
                .map_err(|_| ProjectError::Invalid("GPU asset upload failed"))?;
        }
        upload
            .finish_snapshot(snapshot)
            .map_err(|_| ProjectError::Invalid("Gaussian asset snapshot invalid"))?
            .publish()
            .map_err(|_| ProjectError::Invalid("GPU asset publication failed"))?;
        Ok(())
    }

    fn preflight_persisted_assets(
        &self,
        assets: &[GaussianAsset],
    ) -> Result<Vec<pensieve_scene::PointSnapshot>, ProjectError> {
        let snapshots = assets
            .iter()
            .map(|asset| {
                asset
                    .points
                    .snapshot_at(asset.index.version)
                    .map_err(|_| ProjectError::Invalid("Gaussian asset history missing"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.preflight_snapshot_budget(&snapshots)?;
        Ok(snapshots)
    }

    fn preflight_snapshot_budget(
        &self,
        snapshots: &[pensieve_scene::PointSnapshot],
    ) -> Result<(), ProjectError> {
        let mut reservations = Vec::with_capacity(snapshots.len());
        for snapshot in snapshots {
            let parameters = snapshot.parameters();
            if parameters.is_empty() {
                return Err(ProjectError::Invalid("empty Gaussian asset"));
            }
            let count = parameters.len() as u64;
            let stride = (11 + 3 * parameters.sh_count()) as u64 * 4;
            let size = count
                .checked_mul(stride)
                .ok_or(ProjectError::Invalid("Gaussian asset size overflow"))?;
            let staging = u64::from(parameters.len().min(32) as u32) * stride;
            let host_bytes = size
                .checked_add(64 * count)
                .and_then(|bytes| bytes.checked_add(8 * count.div_ceil(32)))
                .ok_or(ProjectError::Invalid("Gaussian asset budget overflow"))?;
            let host = self
                .assets
                .cpu_ledger()
                .reserve_kind(AllocationKind::Parameters, host_bytes)
                .map_err(|_| ProjectError::Invalid("GPU asset budget preflight failed"))?;
            let device = Gpu::global_ledger()
                .ok_or(ProjectError::Invalid("GPU ledger unavailable"))?
                .reserve_model_kind(
                    AllocationKind::Parameters,
                    size.checked_add(staging)
                        .ok_or(ProjectError::Invalid("GPU asset budget overflow"))?,
                    count,
                )
                .map_err(|_| ProjectError::Invalid("GPU asset budget preflight failed"))?;
            reservations.push((host, device));
        }
        drop(reservations);
        Ok(())
    }

    fn restore_scene_backup(
        &mut self,
        state: pensieve_application::viewer::SceneState,
        old_assets: Vec<(PersistedAsset, pensieve_scene::PointSnapshot)>,
    ) -> Result<(), ProjectError> {
        let old_records = old_assets
            .iter()
            .map(|(record, _)| record.clone())
            .collect::<Vec<_>>();
        for (record, snapshot) in old_assets {
            self.upload_persisted_snapshot(record.version, snapshot)?;
        }
        self.viewer
            .mount_persisted(
                state.project,
                old_records,
                state.selected,
                state.preview,
                state.hidden_groups,
                state.names,
                state.node_transforms,
                state.next_node,
            )
            .map_err(|_| ProjectError::Changed)
    }

    fn mount_workspace(
        &mut self,
        mounted: &Mounted,
    ) -> Result<Option<StudioDocument>, ProjectError> {
        let Some(workspace) = mounted.workspace.as_ref() else {
            return Ok(None);
        };
        let project = mounted
            .lease
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let scene = workspace.document.live().scene().clone();
        let versions = scene.versions().collect::<std::collections::BTreeSet<_>>();
        let mut records = Vec::new();
        let mut names = std::collections::BTreeMap::new();
        let mut disk_assets = Vec::new();
        // Node names are the persisted Studio asset labels.  Seed them before
        // adding fallback catalog names so opening a project cannot rename an
        // asset to an implementation-derived `asset-*` label.
        for node in &scene.nodes {
            if let Some(instance) = node.instance() {
                names
                    .entry(instance.version.asset)
                    .or_insert_with(|| node.name.clone());
            }
        }
        for version in versions {
            let asset = match project.gaussian_asset(version) {
                Ok(asset) => asset,
                Err(ProjectError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                    return Err(ProjectError::Invalid("remount source missing"));
                }
                Err(error) => return Err(error),
            };
            names
                .entry(version.asset)
                .or_insert_with(|| format!("asset-{}", version.asset.0));
            records.push(PersistedAsset {
                version,
                parent: asset.index.lineage.parent_version,
                sources: asset
                    .index
                    .lineage
                    .sources
                    .iter()
                    .map(|source| source.version)
                    .collect(),
            });
            disk_assets.push(asset);
        }
        let (graph, selected, preview, hidden, node_names, transforms, next_node) =
            Self::scene_graph(&scene, &names)?;

        let backup = self.viewer.scene_state().map(|state| {
            // Metadata-only versions remain in the asset library after their
            // last scene reference is released. They have no GPU payload to
            // preserve, so the rollback snapshot must follow the live scene
            // references instead of iterating every catalog card.
            let assets = state
                .project
                .referenced_assets()
                .map(|asset| {
                    let record = self
                        .viewer
                        .versions()
                        .get(&asset)
                        .ok_or(ProjectError::Invalid("current GPU asset missing"))?;
                    let snapshot = self
                        .viewer
                        .resolve(record.version)
                        .map_err(|_| ProjectError::Invalid("current GPU asset missing"))?
                        .points()
                        .snapshot_at(record.version)
                        .map_err(|_| ProjectError::Invalid("current GPU history missing"))?;
                    Ok((
                        PersistedAsset {
                            version: record.version,
                            parent: record.parent_version,
                            sources: self.viewer.asset_lineage(record.version).map_err(|_| {
                                ProjectError::Invalid("current asset lineage missing")
                            })?,
                        },
                        snapshot,
                    ))
                })
                .collect::<Result<Vec<_>, ProjectError>>();
            assets.map(|assets| (state, assets))
        });
        let mut backup = match backup {
            Some(Ok(backup)) => Some(backup),
            Some(Err(error)) => return Err(error),
            None => None,
        };
        let snapshots = self.preflight_persisted_assets(&disk_assets)?;
        let mut preflight_document = workspace.document.clone();
        let instance_ids = preflight_document
            .live()
            .scene()
            .nodes
            .iter()
            .filter_map(|node| node.instance().map(|_| node.id))
            .collect::<Vec<_>>();
        preflight_document
            .evaluate_instances(instance_ids)
            .map_err(|_| ProjectError::Invalid("scene evaluation failed"))?;
        let current_project_id = self
            .document
            .mounted
            .as_ref()
            .map(|mounted| mounted.metadata.project_id.as_str());
        let can_reuse = current_project_id == Some(mounted.metadata.project_id.as_str())
            && self.viewer.project().is_some()
            && disk_assets.iter().all(|asset| {
                self.viewer
                    .gpu()
                    .asset_store()
                    .get(asset.index.version.asset)
                    .is_some_and(|current| current.points().version() == asset.index.version)
            });
        if !can_reuse && self.viewer.project().is_some() {
            self.viewer
                .close_scene()
                .map_err(|_| ProjectError::Changed)?;
            self.viewer.collect_released_assets();
        }
        let mut uploaded = Vec::new();
        for (asset, snapshot) in disk_assets.iter().zip(snapshots) {
            if can_reuse
                && self
                    .viewer
                    .gpu()
                    .asset_store()
                    .get(asset.index.version.asset)
                    .is_some_and(|current| current.points().version() == asset.index.version)
            {
                continue;
            }
            if let Err(error) = self.upload_persisted_snapshot(asset.index.version, snapshot) {
                for id in uploaded {
                    let _ = self.viewer.gpu().release_asset(id);
                }
                self.viewer.collect_released_assets();
                if let Some((state, old_assets)) = backup.take() {
                    let _ = self.viewer.close_scene();
                    self.viewer.collect_released_assets();
                    self.restore_scene_backup(state, old_assets)?;
                }
                return Err(error);
            }
            uploaded.push(asset.index.version.asset);
        }
        if let Err(error) = self.viewer.mount_persisted(
            graph, records, selected, preview, hidden, node_names, transforms, next_node,
        ) {
            for id in uploaded {
                let _ = self.viewer.gpu().release_asset(id);
            }
            self.viewer.collect_released_assets();
            let still_old = backup.as_ref().is_some_and(|(state, _)| {
                self.viewer
                    .scene_state()
                    .is_some_and(|current| current.project == state.project)
            });
            if !still_old && let Some((state, old_assets)) = backup.take() {
                let _ = self.viewer.close_scene();
                self.viewer.collect_released_assets();
                self.restore_scene_backup(state, old_assets)?;
            }
            return Err(ProjectError::Invalid(match error {
                pensieve_gpu::AssetError::Missing(_) => "GPU scene asset missing",
                pensieve_gpu::AssetError::Duplicate(_) => "GPU scene duplicate asset",
                pensieve_gpu::AssetError::Graph(_) => "GPU scene graph failed",
                pensieve_gpu::AssetError::Upload(message) if message.contains("missing asset") => {
                    "GPU scene missing asset reference"
                }
                pensieve_gpu::AssetError::Upload(message) if message.contains("selection") => {
                    "GPU scene selection failed"
                }
                pensieve_gpu::AssetError::Upload(_) => "GPU scene upload failed",
                _ => "GPU scene assembly failed",
            }));
        }
        self.viewer.collect_released_assets();
        let mut document = workspace.document.clone();
        let instance_ids = document
            .live()
            .scene()
            .nodes
            .iter()
            .filter_map(|node| node.instance().map(|_| node.id))
            .collect::<Vec<_>>();
        document
            .evaluate_instances(instance_ids)
            .map_err(|_| ProjectError::Invalid("scene evaluation failed"))?;
        let (history_bytes_cache, history_entry_bytes) =
            StudioDocument::calculate_history_bytes(&document);
        Ok(Some(StudioDocument {
            document,
            history_bytes_cache,
            history_entry_bytes,
        }))
    }

    fn viewer_scene(&self) -> Scene {
        use pensieve_application::viewer::NodeKind;
        let Some(graph) = self.viewer.project() else {
            return Scene::default();
        };
        let mut scene = Scene {
            id: graph.scene_id().0,
            ..Default::default()
        };
        for row in self.viewer.rows() {
            let mut node = Node::new(
                row.id.0,
                row.node.parent.map(|id| id.0),
                row.name,
                Kind::Group,
            );
            node.visible = row.visible;
            let local = self.viewer.node_transform(row.id).unwrap_or_default();
            if let NodeKind::Instance(asset) = row.node.kind {
                let state = graph.instance(row.id).expect("viewer instance");
                let mut model = Instance::new(self.viewer.versions()[&asset].version);
                model.tint = state.tint;
                model.opacity = state.opacity;
                if let Some(document) = &self.editor_document
                    && let Ok(editor) = document.document.live().editor(row.id.0)
                {
                    model.enabled = editor.modifiers.stack_enabled();
                    model.stack_version = editor.modifiers.stack_version();
                    model.modifiers = editor.modifiers.nodes().to_vec();
                    model.mode = editor.application_mode;
                }
                node.kind = Kind::Instance(model);
            }
            let (scale, rotation, position) = local.matrix().to_scale_rotation_translation();
            node.local = pensieve_editor::Transform {
                translation: position.to_array(),
                rotation_xyzw: rotation.to_array(),
                scale: scale.to_array(),
            };
            scene.nodes.push(node);
        }
        scene
    }

    fn has_document(&self) -> bool {
        self.document.mounted.is_some()
            || self.document.untitled
            || self.document.source.is_some()
            || self.populated()
    }

    /// Return the complete verified run catalog for the dark-room shell.
    /// Checkpoint validation is deliberately performed for every run so a
    /// damaged record is shown as damaged and can never be treated as a
    /// resumable checkpoint.
    fn invalidate_training_run_cache(&mut self) {
        self.run_cards_cache = None;
    }

    pub(crate) fn training_run_cards(&mut self) -> Result<Vec<RunCard>, ProjectError> {
        let mounted = self
            .document
            .mounted
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let project_id = mounted.metadata.project_id.clone();
        let revision = mounted.metadata.revision;
        if let Some(cache) = &self.run_cards_cache
            && cache.project_id == project_id
            && cache.revision == revision
        {
            return cache
                .cards
                .clone()
                .ok_or(ProjectError::Invalid("run catalog unavailable"));
        }
        let lease = mounted
            .lease
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let result = (|| {
            let mut cards = Vec::new();
            for id in lease.run_ids()? {
                let Ok(run) = lease.run(&id) else {
                    cards.push(RunCard {
                        id,
                        branch: String::new(),
                        parent: None,
                        checkpoints: Vec::new(),
                        damaged_checkpoints: Vec::new(),
                        damaged: true,
                        archived: false,
                        exact_resume: false,
                    });
                    continue;
                };
                let (summary, summary_failed) = match lease.checkpoint_summary(&id) {
                    Ok(summary) => (summary, false),
                    Err(_) => (
                        pensieve_project::checkpoint::CheckpointSummary::default(),
                        true,
                    ),
                };
                let archived = run
                    .metrics
                    .last()
                    .is_some_and(|metric| metric.step >= run.config.max_steps);
                cards.push(RunCard {
                    id,
                    branch: run.config.branch,
                    parent: run.config.parent_run,
                    checkpoints: summary.healthy_steps,
                    damaged_checkpoints: summary.damaged_steps.clone(),
                    damaged: summary_failed || !summary.damaged_steps.is_empty(),
                    archived,
                    exact_resume: summary.exact_resume,
                });
            }
            cards.sort_by(|left, right| left.id.cmp(&right.id));
            Ok(cards)
        })();
        match result {
            Ok(cards) => {
                self.run_cards_cache = Some(RunCardsCache {
                    project_id,
                    revision,
                    cards: Some(cards.clone()),
                });
                Ok(cards)
            }
            Err(error) => {
                self.run_cards_cache = Some(RunCardsCache {
                    project_id,
                    revision,
                    cards: None,
                });
                Err(error)
            }
        }
    }

    fn derive_run_branch(&mut self, run_id: &str) -> Result<String, ProjectError> {
        let mounted = self
            .document
            .mounted
            .as_mut()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        if mounted.reader {
            return Err(ProjectError::Invalid("read-only project"));
        }
        let path = mounted.path.clone();
        let lease = mounted
            .lease
            .take()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let project = match Arc::try_unwrap(lease) {
            Ok(project) => project,
            Err(lease) => {
                mounted.lease = Some(lease);
                return Err(ProjectError::Busy);
            }
        };
        let result = (|| -> Result<String, ProjectError> {
            let source = project.run(run_id)?;
            if !source
                .metrics
                .last()
                .is_some_and(|metric| metric.step >= source.config.max_steps)
            {
                return Err(ProjectError::Invalid("run is not archived"));
            }
            let base = format!("{run_id}-branch");
            let existing = project.run_ids()?;
            let mut id = base.clone();
            for suffix in 2..=10_000 {
                if existing.iter().all(|candidate| candidate != &id) {
                    break;
                }
                id = format!("{base}-{suffix}");
            }
            if existing.iter().any(|candidate| candidate == &id) {
                return Err(ProjectError::Invalid("run branch id exhausted"));
            }
            let mut config = source.config;
            config.run_id = id.clone();
            config.branch = format!("{}-derived", config.branch);
            config.parent_run = Some(run_id.to_owned());
            let workspace = project
                .load_scene()?
                .ok_or(ProjectError::Invalid("missing project workspace"))?;
            let session = project.into_save_session(workspace.document, workspace.workflow)?;
            let mut coordinator =
                pensieve_application::save_generation::Coordinator::new(session, true, None);
            coordinator.session_mut().queue_run(Run {
                config,
                metrics: Vec::new(),
                evaluations: Vec::new(),
            });
            coordinator.request(SaveSource::Manual)?;
            coordinator.wait()?;
            drop(coordinator);
            let reopened = Project::open(&path)?;
            mounted.metadata = reopened.metadata().clone();
            mounted.lease = Some(Arc::new(reopened));
            Ok(id)
        })();
        if result.is_err() && mounted.lease.is_none() {
            mounted.lease = Project::open(&path).ok().map(Arc::new);
            mounted.reader = mounted.lease.is_none();
            if let Some(lease) = &mounted.lease {
                mounted.metadata = lease.metadata().clone();
            }
        }
        if result.is_ok() {
            self.invalidate_training_run_cache();
        }
        result
    }

    /// Resolve the newest verified checkpoint and make its run the active
    /// training target. The checkpoint position read validates the sealed
    /// editor asset before the UI exposes a started resume path.
    fn resume_run(&mut self, run_id: &str, step: u32) -> Result<(), ProjectError> {
        let mounted = self
            .document
            .mounted
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        if mounted.reader {
            return Err(ProjectError::Invalid("read-only project"));
        }
        let project = mounted
            .lease
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let loaded = project.load_checkpoint_verified(run_id, step)?;
        let run = project.run(run_id)?;
        if let Some(position) = loaded.position.as_ref()
            && self.viewer.resolve(position.version).is_err()
        {
            return Err(ProjectError::Invalid("checkpoint asset is not mounted"));
        }
        let config = pensieve_application::TrainingConfig {
            sample: run.config.sample,
            max_steps: run.config.max_steps,
            rates: run.config.rates,
        };
        let workspace = self.training.get_or_insert_default();
        workspace
            .start_resumed(
                self.viewer.share_gpu(),
                &self.brush,
                config,
                loaded,
                project.clone(),
            )
            .map_err(|_| ProjectError::Invalid("checkpoint trainer restore"))?;
        self.run_selected = Some(run_id.to_owned());
        // Exact resume owns a fixed-topology worker even in builds where the
        // synthetic training capability is unavailable. Keep the History Dock
        // click on the real training panel so the restored payload is visible.
        self.open_work_panel(WorkPanel::Training);
        Ok(())
    }

    fn project_path(&self) -> Option<&Path> {
        self.document
            .mounted
            .as_ref()
            .map(|m| m.path.as_path())
            .or(self.document.source.as_deref())
    }

    fn project_status(&self) -> ProjectStatus {
        if self.document.saving.is_some() {
            ProjectStatus::Saving
        } else if self.document.failure.is_some() {
            ProjectStatus::Failed
        } else if self.scene_read_only() {
            ProjectStatus::ReadOnly
        } else if self.document.saved.as_ref() == Some(&self.viewer_scene()) {
            ProjectStatus::Saved
        } else {
            ProjectStatus::Dirty
        }
    }

    fn maybe_autosave(&mut self, ctx: &egui::Context) {
        if self.document.saving.is_some()
            || !self.has_document()
            || self.scene_read_only()
            || self
                .document
                .mounted
                .as_ref()
                .is_none_or(|mounted| mounted.reader || mounted.lease.is_none())
        {
            return;
        }
        let scene = self.viewer_scene();
        if self.document.autosave_scene.as_ref() == Some(&scene) {
            return;
        }
        let elapsed = self
            .document
            .autosave_last
            .map_or(Duration::from_secs(30), |last| last.elapsed());
        if elapsed < Duration::from_secs(30) {
            ctx.request_repaint_after(Duration::from_secs(30).saturating_sub(elapsed));
            return;
        }
        if self.begin_save(None, false, SaveSource::Auto) {
            self.document.autosave_last = Some(Instant::now());
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn recovery_label(&self, source: Option<SaveSource>) -> &'static str {
        match source {
            Some(SaveSource::Auto) => self.tr("project.recovery_autosave_label"),
            Some(SaveSource::Close) => self.tr("project.recovery_close_label"),
            Some(SaveSource::Manual) => self.tr("project.recovery_manual_label"),
            None => self.tr("project.recovery_legacy_label"),
        }
    }

    fn recover_generation(&mut self, generation: i64, ctx: &egui::Context) {
        let Some(prompt) = self.recovery_prompt.take() else {
            return;
        };
        if prompt.read_only {
            return;
        }
        let path = prompt.path;
        let result = Recovery::<Project>::check(&path)
            .and_then(|recovery| recovery.recover(generation).map(|_| ()))
            .map_err(|_| ProjectError::Invalid("recovery failed"));
        if result.is_err() {
            self.shell.warning = Some("project.recovery_failed");
            return;
        }
        self.recovery_bypass = Some(path.clone());
        self.mount_document(path);
        ctx.request_repaint();
    }

    fn project_recovery_card(&mut self, ctx: &egui::Context) -> bool {
        let Some(prompt) = self.recovery_prompt.as_ref() else {
            return false;
        };
        let mut action = None;
        let read_only = prompt.read_only;
        let candidates = prompt.candidates.clone();
        egui::Modal::new(egui::Id::new("studio.project.recovery")).show(ctx, |ui| {
            ui.heading(self.tr("project.recovery_title"));
            ui.label(if read_only {
                self.tr("project.recovery_read_only")
            } else if candidates.iter().any(|candidate| candidate.current) {
                self.tr("project.recovery_autosave")
            } else {
                self.tr("project.recovery_current_missing")
            });
            if !read_only {
                ui.label(self.tr("project.recovery_previous_hint"));
            }
            for candidate in &candidates {
                let label = pensieve_ui::i18n::format(
                    "project.recovery_candidate",
                    self.preferences.language,
                    &[
                        ("generation", &candidate.generation.to_string()),
                        ("source", self.recovery_label(candidate.source)),
                        ("state", self.tr("project.recovery_verified")),
                    ],
                )
                .unwrap();
                let enabled = !read_only;
                let response = ui.add_enabled(enabled, egui::Button::new(label));
                if !enabled {
                    response.on_disabled_hover_text(self.tr("project.recovery_read_only"));
                } else if response.clicked() {
                    action = Some(candidate.generation);
                }
            }
            let cancel = ui.button(self.tr("project.recovery_cancel"));
            if cancel.clicked() || ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
                action = Some(i64::MIN);
            }
        });
        if let Some(generation) = action {
            if generation != i64::MIN {
                self.recover_generation(generation, ctx);
            } else {
                self.recovery_prompt = None;
                ctx.request_repaint();
            }
        }
        true
    }

    fn busy_clone_destination(path: &Path) -> PathBuf {
        let stem = path
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("project");
        for index in 0..1000 {
            let suffix = if index == 0 {
                "-clone".to_owned()
            } else {
                format!("-clone-{index}")
            };
            let candidate = path.with_file_name(format!("{stem}{suffix}.pensieve"));
            if !candidate.exists() {
                return candidate;
            }
        }
        path.with_file_name(format!("{stem}-clone.pensieve"))
    }

    fn busy_project_card(&mut self, ctx: &egui::Context) -> bool {
        let Some(prompt) = self.busy_prompt.as_ref() else {
            return false;
        };
        let path = prompt.path.clone();
        let mut action = None;
        egui::Modal::new(egui::Id::new("studio.project.busy")).show(ctx, |ui| {
            ui.heading(self.tr("project.busy_title"));
            ui.label(self.tr("project.busy_body"));
            let read_only = ui.button(self.tr("project.busy_readonly"));
            if read_only.clicked() {
                action = Some(0);
            }
            let clone = ui.button(self.tr("project.busy_clone"));
            if clone.clicked() {
                action = Some(1);
            }
            let cancel = ui.button(self.tr("project.busy_cancel"));
            if cancel.clicked() || ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
                action = Some(2);
            }
        });
        match action {
            Some(0) => {
                self.busy_prompt = None;
                match Mounted::open_read_only(path) {
                    Ok(mounted) => self.finish_mount(mounted),
                    Err(_) => self.shell.warning = Some("project.open_failed"),
                }
                ctx.request_repaint();
            }
            Some(1) => {
                self.busy_prompt = None;
                let destination = Self::busy_clone_destination(&path);
                match Project::restore(&path, &destination) {
                    Ok(project) => {
                        drop(project);
                        self.recovery_bypass = Some(destination.clone());
                        self.mount_document(destination);
                    }
                    Err(_) => self.shell.warning = Some("project.clone_failed"),
                }
                ctx.request_repaint();
            }
            Some(2) => {
                self.busy_prompt = None;
                ctx.request_repaint();
            }
            _ => {}
        }
        true
    }

    fn begin_media_picker(&mut self, frame: &eframe::Frame, ctx: &egui::Context) {
        use pensieve_studio::dialogs::Native;
        let mut native = Native {
            frame,
            context: ctx,
            filter: None,
        };
        self.media_picker = true;
        self.dialog_active = true;
        #[cfg(test)]
        if let Some((outcome, seen)) = self.test_picker.as_mut() {
            struct Picker(pensieve_studio::dialogs::Outcome);
            impl pensieve_studio::dialogs::DialogPort for Picker {
                fn start(
                    &mut self,
                    operation: pensieve_studio::dialogs::Operation,
                    completion: pensieve_studio::dialogs::Completion,
                ) {
                    assert_eq!(operation, pensieve_studio::dialogs::Operation::PickFolder);
                    completion.deliver(self.0.clone());
                }
            }
            seen.clear();
            let mut picker = Picker(outcome.clone());
            self.media_request = self.dialogs.pick_folder(&mut picker);
            return;
        }
        self.media_request = self.dialogs.pick_folder(&mut native);
        if self.media_request.is_none() {
            self.media_picker = false;
            self.dialog_active = false;
        }
    }

    fn media_reconnect_card(&mut self, frame: &eframe::Frame, ctx: &egui::Context) -> bool {
        let Some(prompt) = self.media_prompt.as_ref() else {
            return false;
        };
        let missing = prompt.missing.to_string();
        let mut pick = false;
        let mut cancel = false;
        egui::Modal::new(egui::Id::new("studio.project.media-reconnect")).show(ctx, |ui| {
            ui.heading(self.tr("project.media_reconnect_title"));
            ui.label(
                pensieve_ui::i18n::format(
                    "project.media_reconnect_body",
                    self.preferences.language,
                    &[("count", &missing)],
                )
                .unwrap(),
            );
            let pick_response = ui.add_enabled(
                !self.media_picker,
                egui::Button::new(self.tr("project.media_reconnect_pick")),
            );
            if !pick_response.enabled() {
                pick_response.on_disabled_hover_text(self.tr("project.media_reconnect_pending"));
            } else if pick_response.clicked() {
                pick = true;
            }
            if self.shell.warning == Some("project.media_reconnect_failed") {
                ui.colored_label(
                    egui::Color32::from_rgb(248, 113, 113),
                    self.tr("project.media_reconnect_failed"),
                );
            }
            if ui
                .button(self.tr("project.media_reconnect_cancel"))
                .clicked()
                || ctx.input(|input| input.key_pressed(egui::Key::Escape))
            {
                cancel = true;
            }
        });
        if pick && !self.media_picker {
            self.begin_media_picker(frame, ctx);
        }
        if cancel {
            if let Some(request) = self.media_request.take() {
                let _ = self.dialogs.cancel(&request);
            }
            self.media_prompt = None;
            self.media_picker = false;
            self.dialog_active = false;
            self.shell.warning = None;
            ctx.request_repaint();
        }
        true
    }

    pub(crate) fn exit_dirty(&self) -> bool {
        self.has_document()
            && matches!(
                self.project_status(),
                ProjectStatus::Dirty | ProjectStatus::Failed
            )
    }

    fn exit_active_task(&self) -> bool {
        self.document.saving.is_some()
            || self
                .load
                .as_ref()
                .is_some_and(|load| load.progress().result.is_none())
            || self.shell.has_active_task()
            || self.export_active()
            || self.overwrite.is_some()
            || self
                .training
                .as_ref()
                .is_some_and(training::Workspace::is_active)
            || self
                .photos
                .as_ref()
                .is_some_and(photos::Workspace::is_active)
    }

    fn exit_save_availability(&self) -> SaveAvailability {
        if self.document.saving.is_some() {
            return SaveAvailability::disabled("exit.save_busy");
        }
        if self.scene_read_only() {
            return SaveAvailability::disabled("exit.save_readonly");
        }
        if self.document.mounted.is_none() {
            return SaveAvailability::disabled("exit.save_missing_path");
        }
        SaveAvailability::enabled()
    }

    pub(super) fn request_exit(&mut self, intent: ExitIntent, ctx: &egui::Context) -> bool {
        if !matches!(intent, ExitIntent::OpenProject) {
            self.shell.clear_open_after_discard();
            self.recent_relocation = None;
        }
        let dirty = self.exit_dirty();
        let active = self.exit_active_task();
        match self.exit_guard.request(intent, dirty, active) {
            GuardDecision::Allow => true,
            GuardDecision::Blocked(_) => {
                if matches!(intent, ExitIntent::CloseWindow) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
                self.controls.cancel();
                self.viewport.suspend();
                if let Some(dispatch) = &mut self.input {
                    dispatch.suspend();
                }
                true
            }
        }
    }

    fn perform_pending_exit(
        &mut self,
        pending: pensieve_ui::exit::PendingExit,
        ctx: &egui::Context,
    ) {
        match pending.intent {
            ExitIntent::CloseWindow => {
                self.close_approved = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            ExitIntent::NewProject => self.leave(shell::Item::New),
            ExitIntent::Welcome => self.leave(shell::Item::Welcome),
            ExitIntent::OpenProject => self.leave(shell::Item::Open),
        }
    }

    fn publish_checkpoint(
        &mut self,
        snapshot: pensieve_engine::checkpoint::Snapshot,
        loaded: LoadedCheckpoint,
    ) -> Result<(), ProjectError> {
        let mounted = self
            .document
            .mounted
            .as_mut()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        if mounted.reader {
            return Err(ProjectError::Invalid("read-only project"));
        }
        let path = mounted.path.clone();
        let project = mounted
            .lease
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        if !self.checkpoint_write_failure
            && project
                .load_checkpoint(&loaded.contract, loaded.clip, snapshot.manifest.step)?
                .is_some_and(|bytes| bytes == loaded.bytes)
        {
            return Ok(());
        }
        let lease = mounted
            .lease
            .take()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let project = match Arc::try_unwrap(lease) {
            Ok(project) => project,
            Err(lease) => {
                mounted.lease = Some(lease);
                return Err(ProjectError::Busy);
            }
        };
        let result = match project.prepare_checkpoint(
            &loaded.contract,
            loaded.clip,
            &snapshot,
            loaded.bytes,
        ) {
            Ok(checkpoint) if self.checkpoint_write_failure => {
                project.publish_checkpoint_with(checkpoint, |_| false, |_, _| Ok(()))
            }
            Ok(checkpoint) => project.publish_checkpoint(checkpoint),
            Err(error) => Err(error),
        };
        let reopened = Project::open(&path).ok().map(Arc::new);
        match result {
            Ok(()) => {
                mounted.lease = reopened;
                Ok(())
            }
            Err(error) => {
                mounted.lease = reopened;
                Err(error)
            }
        }
    }

    fn cancel_exit_tasks(&mut self) -> bool {
        if let Some(load) = &self.load {
            load.cancel();
        }
        let mut training_checkpoint = None;
        if let Some(training) = &mut self.training {
            if training.safe_checkpoint_failed() {
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
            if training.is_active() && training.stop_for_exit().is_err() {
                training.mark_safe_checkpoint_failed();
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
            training_checkpoint = training.safe_checkpoint_parts();
            if training_checkpoint.is_none() && training.is_active() {
                training.mark_safe_checkpoint_failed();
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
        }
        let mut photo_checkpoint = None;
        if let Some(photos) = &mut self.photos {
            if photos.safe_checkpoint_failed() {
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
            if photos.is_active() && photos.stop_for_exit().is_err() {
                photos.mark_safe_checkpoint_failed();
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
            if photos.is_active() || photos.safe_checkpoint_failed() {
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
            photo_checkpoint = photos.safe_checkpoint_parts();
            if photo_checkpoint.is_none() && photos.is_active() {
                photos.mark_safe_checkpoint_failed();
                self.exit_guard.set_error("exit.safe_checkpoint_failed");
                return false;
            }
        }
        if let Some((snapshot, loaded)) = training_checkpoint
            && self.publish_checkpoint(snapshot, loaded).is_err()
        {
            if let Some(training) = &mut self.training {
                training.mark_safe_checkpoint_failed();
            }
            self.exit_guard.set_error("exit.safe_checkpoint_failed");
            return false;
        }
        if let Some((snapshot, loaded)) = photo_checkpoint
            && self.publish_checkpoint(snapshot, loaded).is_err()
        {
            if let Some(photos) = &mut self.photos {
                photos.mark_safe_checkpoint_failed();
            }
            self.exit_guard.set_error("exit.safe_checkpoint_failed");
            return false;
        }
        self.training = None;
        self.photos = None;
        self.work_panel = None;
        self.overwrite = None;
        self.shell.busy = false;
        true
    }

    fn begin_save(
        &mut self,
        destination: Option<PathBuf>,
        for_exit: bool,
        save_source: SaveSource,
    ) -> bool {
        let destination = destination.map(|path| std::path::absolute(&path).unwrap_or(path));
        let destination = destination.filter(|path| {
            self.document
                .mounted
                .as_ref()
                .is_none_or(|mounted| mounted.path != *path)
        });
        let external = self.document.mounted.as_ref().is_some_and(|m| m.external);
        if self.document.saving.is_some()
            || !self.has_document()
            || self.shell.busy
            || (destination.is_none() && self.scene_read_only())
            || (destination.is_none()
                && self
                    .document
                    .mounted
                    .as_ref()
                    .is_none_or(|mounted| mounted.lease.is_none()))
        {
            if self.document.saving.is_some() {
                self.document.failure = Some("project.save_busy");
            }
            if for_exit {
                self.document.failure = Some("project.save_failed");
                self.save_in_flight = false;
                self.exit_guard.set_error("exit.save_failed");
            }
            return false;
        }
        let scene = self.viewer_scene();
        if let Some(editor) = self.editor_document.as_mut() {
            let points = scene
                .versions()
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .map(|version| {
                    self.viewer
                        .resolve(version)
                        .map_err(|error| error.to_string())
                        .and_then(|host| {
                            host.points()
                                .snapshot_at(version)
                                .map_err(|error| format!("{error:?}"))
                        })
                        .and_then(|snapshot| {
                            pensieve_scene::AssetPoints::restore(snapshot)
                                .map(Arc::new)
                                .map_err(|error| format!("{error:?}"))
                        })
                })
                .collect::<Result<Vec<_>, _>>();
            match points.and_then(|points| editor.sync_viewer(scene.clone(), points)) {
                Ok(_) => {}
                Err(error) => {
                    self.document.failure = Some("project.save_failed");
                    if for_exit {
                        self.save_in_flight = false;
                        self.exit_guard.set_error("project.save_failed");
                    }
                    self.notice = Some(error);
                    return false;
                }
            }
        }
        let assets = scene
            .versions()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|version| self.viewer.resolve(version))
            .collect::<Result<Vec<_>, _>>();
        let Ok(assets) = assets else {
            self.document.failure = Some("project.save_failed");
            if for_exit {
                self.save_in_flight = false;
                self.exit_guard.set_error("exit.save_failed");
            }
            return false;
        };
        let document_snapshot = self
            .editor_document
            .as_ref()
            .filter(|document| document.document.live().scene() == &scene)
            .map(|document| document.document.clone());
        let source_path = self
            .document
            .mounted
            .as_ref()
            .map(|mounted| mounted.path.clone());
        let frozen = FrozenScene {
            scene,
            assets,
            document_snapshot,
            source_path,
        };
        let current = self.document.mounted.as_mut();
        let Some(path) = destination
            .as_ref()
            .or_else(|| current.as_ref().map(|m| &m.path))
            .cloned()
        else {
            if for_exit {
                self.document.failure = Some("project.save_failed");
                self.save_in_flight = false;
                self.exit_guard.set_error("exit.save_failed");
            }
            return false;
        };
        // Clone the pinned input, never reopen a mutable pathname for Save As.
        let source = current
            .as_ref()
            .filter(|_| destination.is_some())
            .and_then(|m| m.lease.clone());
        let lease = if destination.is_none() {
            current.and_then(|m| m.lease.take())
        } else {
            None
        };
        self.document.failure = None;
        self.document.announced = false;
        self.document.save_serial = self.document.save_serial.saturating_add(1);
        let save_serial = self.document.save_serial;
        let cancel = Arc::new(AtomicBool::new(false));
        self.document.save_cancel = Some(cancel.clone());
        let (monitor, progress) = SaveMonitor::channel();
        self.document.save_monitor = Some(monitor.clone());
        self.document.save_progress = None;
        self.document.save_source = Some(save_source);
        self.save_in_flight = for_exit;
        self.document.saving = Some(std::thread::spawn(move || {
            let mut progress = progress;
            let (project, generation) = if destination.is_some() {
                if external && source.is_none() {
                    return Err(ProjectError::Changed);
                }
                if !progress(SaveProgress {
                    phase: SavePhase::Staging,
                    completed_units: 0,
                    total_units: 1,
                }) {
                    return Err(ProjectError::Invalid("save cancelled"));
                }
                let project = frozen.create(&path, source.as_deref(), &cancel)?;
                if !progress(SaveProgress {
                    phase: SavePhase::Committing,
                    completed_units: 1,
                    total_units: 1,
                }) {
                    return Err(ProjectError::Invalid("save cancelled"));
                }
                (project, 0)
            } else {
                let generation = frozen.publish(
                    lease
                        .and_then(Arc::into_inner)
                        .ok_or(ProjectError::Changed)?,
                    external,
                    save_source,
                    cancel.clone(),
                    monitor.clone(),
                    progress,
                )?;
                (Project::open(&path)?, generation)
            };
            Ok(SaveResult {
                mounted: Mounted {
                    path,
                    metadata: project.metadata().clone(),
                    lease: Some(Arc::new(project)),
                    reader: false,
                    external,
                    catalog: None,
                    workspace: None,
                },
                scene: frozen.scene,
                generation,
                serial: save_serial,
                source: save_source,
            })
        }));
        true
    }

    fn cancel_save(&mut self) -> bool {
        let Some(cancel) = &self.document.save_cancel else {
            return false;
        };
        cancel.store(true, Ordering::Release);
        if let Some(monitor) = &self.document.save_monitor {
            monitor.cancel();
        }
        true
    }

    fn poll_save(&mut self, ctx: &egui::Context) {
        if let Some(monitor) = &self.document.save_monitor
            && let Some(progress) = monitor.take_progress()
        {
            self.document.save_progress = Some(progress);
        }
        let Some(job) = &self.document.saving else {
            return;
        };
        // The first pass after invocation must expose progress even for an
        // instant write. Subsequent passes only join a completed worker.
        if !self.document.announced || !job.is_finished() {
            self.document.announced = true;
            ctx.request_repaint_after(Duration::from_millis(16));
            return;
        }
        match self.document.saving.take().unwrap().join() {
            Ok(Ok(result)) => {
                let save_for_exit = self.save_in_flight;
                self.save_in_flight = false;
                self.document.save_cancel = None;
                self.document.save_monitor = None;
                self.document.save_source = None;
                self.document.failure = None;
                self.document.save_progress = Some(SaveProgress {
                    phase: SavePhase::Published,
                    completed_units: 1,
                    total_units: 1,
                });
                if result.serial == self.document.save_serial {
                    self.document.mounted = Some(result.mounted);
                    self.invalidate_training_run_cache();
                    self.document.committed_generation = Some(result.generation);
                    self.document.autosave_scene = Some(result.scene.clone());
                    self.document.autosave_last = Some(Instant::now());
                }
                let scene_matches = self.viewer_scene() == result.scene;
                if result.serial == self.document.save_serial
                    && scene_matches
                    && result.source != SaveSource::Auto
                {
                    self.document.saved = Some(result.scene.clone());
                }
                self.document.untitled = false;
                self.input.as_mut().unwrap().context.read_only = false;
                if save_for_exit
                    && result.serial == self.document.save_serial
                    && scene_matches
                    && let Some(pending) = self.exit_guard.take()
                {
                    self.perform_pending_exit(pending, ctx);
                }
            }
            error => {
                let save_for_exit = self.save_in_flight;
                self.save_in_flight = false;
                self.document.save_cancel = None;
                self.document.save_monitor = None;
                self.document.save_source = None;
                self.document.save_progress = None;
                self.recent_relocation = None;
                if let Some(m) = &mut self.document.mounted
                    && m.lease.is_none()
                {
                    m.lease = Project::open(&m.path)
                        .ok()
                        .filter(|p| p.metadata().project_id == m.metadata.project_id)
                        .map(Arc::new);
                    m.reader = m.lease.is_none();
                    if let Some(lease) = &m.lease {
                        m.metadata = lease.metadata().clone();
                    }
                }
                let failure = match &error {
                    Ok(Err(ProjectError::Invalid("project tools required"))) => {
                        "project.unsupported"
                    }
                    Ok(Err(ProjectError::Busy)) => "project.save_busy",
                    Ok(Err(ProjectError::Invalid("save cancelled"))) => "project.save_cancelled",
                    Ok(Err(ProjectError::Io(error)))
                        if error.kind() == std::io::ErrorKind::StorageFull =>
                    {
                        "project.disk_full"
                    }
                    Ok(Err(ProjectError::PublishedSyncFailed(error)))
                        if error.kind() == std::io::ErrorKind::StorageFull =>
                    {
                        "project.disk_full"
                    }
                    Ok(Err(ProjectError::Io(_))) => "project.write_failed",
                    Ok(Err(ProjectError::PublishedSyncFailed(_))) => "project.durability_unknown",
                    _ => "project.save_failed",
                };
                self.document.failure = Some(failure);
                if save_for_exit && self.exit_guard.pending().is_some() {
                    self.exit_guard.set_error(failure);
                }
            }
        }
    }
}

pub(crate) struct PendingExport {
    version: pensieve_application::viewer::PointVersion,
    draft: pensieve_ui::export::Draft,
    source: Source,
    identity: DestinationIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkPanel {
    Photos,
    Training,
    Inspection,
}

pub(crate) struct Studio {
    document: ProjectState,
    preference_file: Option<PathBuf>,
    fonts: pensieve_studio::fonts::FontManager,
    pub(crate) owner: Handles,
    renderer: Renderer,
    brush: BrushViewer,
    pub(crate) viewer: Viewer,
    pub(crate) scene_bridge: scene_bridge::SceneBridge,
    pub(crate) merge_history: MergeHistory,
    pending: VecDeque<PathBuf>,
    viewport: Viewport,
    pub(crate) loading_card: Option<egui::Rect>,
    budget_recovery_rect: Option<egui::Rect>,
    budget_recovery: Option<BudgetRecoveryState>,
    selecting: bool,
    selection_tool: pensieve_ui::selection::SelectionTool,
    selections: std::collections::BTreeMap<
        pensieve_application::viewer::SceneNodeId,
        pensieve_ui::selection::ClickViewport,
    >,
    pending_selection_restore:
        std::collections::BTreeSet<pensieve_application::viewer::SceneNodeId>,
    shell: shell::Shell,
    targets: targets::Targets,
    telemetry: telemetry::TelemetrySampler,
    presented: telemetry::PresentedFrameTracker,
    presented_scene: Option<
        Vec<(
            pensieve_application::viewer::SceneNodeId,
            pensieve_application::viewer::AssetId,
        )>,
    >,
    compact_scene: bool,
    crop_wireframe: bool,
    actions: Option<pensieve_studio::project_actions::Panel>,
    project: Option<pensieve_ui::project::Desktop<pensieve_project::Project>>,
    pub(crate) asset_panel: pensieve_ui::AssetPanel,
    released_assets: Vec<ReleasedAsset>,
    released_project_id: Option<String>,
    run_cards_cache: Option<RunCardsCache>,
    run_selected: Option<String>,
    replace_confirmation: Option<(Target, pensieve_application::viewer::PointVersion)>,
    shared_toast: Option<(String, Instant)>,
    reimport_picker: Option<Target>,
    queued_reimport: Option<(PathBuf, Target)>,
    loading_reimport: Option<(AssetId, Target)>,
    assets_open: bool,
    inspection: Option<pensieve_ui::ReconstructionPanel>,
    photos: Option<photos::Workspace>,
    work_panel: Option<WorkPanel>,
    pub(crate) result: Option<pensieve_application::pipeline::Report>,
    save_as: String,
    save_sog_as: String,
    sog_version: u32,
    export_status: Option<&'static str>,
    leaving: Option<pensieve_ui::exit::PendingExit>,
    pub(crate) export: Option<export::Session>,
    pub(crate) overwrite: Option<PendingExport>,
    save_as_confirmation: Option<PathBuf>,
    editor: Option<pensieve_studio::editor::Workspace>,
    editor_document: Option<StudioDocument>,
    modifier_preview: Option<ModifierPreview>,
    viewport_drag: Option<ViewportDrag>,
    pending_pointer_events: Vec<egui::Event>,
    gizmo_tool: GizmoTool,
    gizmo_space: pensieve_viewport::gizmo::GizmoSpace,
    editor_escape: bool,
    evaluated_instances: std::collections::BTreeMap<
        pensieve_application::viewer::SceneNodeId,
        Arc<pensieve_scene::EvaluatedScene>,
    >,
    training: Option<training::Workspace>,
    pub(crate) input: Option<pensieve_studio::input::Dispatcher>,
    read_only_override: bool,
    last_dispatched_read_only: bool,
    pub(crate) exit_guard: pensieve_ui::exit::ExitGuard,
    close_approved: bool,
    save_in_flight: bool,
    controls: pensieve_ui::CameraControls,
    pub(crate) hud: pensieve_ui::hud::Hud,
    viewport_rect: Option<egui::Rect>,
    active: Option<pensieve_application::viewer::SceneNodeId>,
    #[cfg(test)]
    pub(crate) sampled: Option<(egui::Rect, u64, u64, usize)>,
    #[cfg(test)]
    pub(crate) sampled_request: Option<ModelRequest>,
    #[cfg(test)]
    pub(crate) sampled_training: Option<Arc<pensieve_viewport::live::Request>>,
    checkpoint_write_failure: bool,
    preview: Preview,
    pub(crate) assets: pensieve_gpu::AssetStore,
    pub(crate) load: Option<Load>,
    pub(crate) interval: Duration,
    path: Option<PathBuf>,
    next: u64,
    error: Option<String>,
    pub(crate) notice: Option<String>,
    toast: Option<(String, Instant)>,
    dialogs: pensieve_studio::dialogs::Dialogs,
    rejected_import: Option<AssetId>,
    #[cfg(test)]
    pub(crate) test_picker: Option<(pensieve_studio::dialogs::Outcome, Vec<String>)>,
    dialog_active: bool,
    dialog_card: Option<pensieve_ui::WelcomeCard>,
    project_picker: Option<bool>,
    drop_preview: Option<self::intent::DropPreview>,
    fit_after_load: bool,
    welcome_action: Option<pensieve_ui::WelcomeAction>,
    recent_relocation: Option<PathBuf>,
    migration_candidate: Option<PathBuf>,
    image: egui::TextureId,
    completed: Arc<AtomicUsize>,
    pub(crate) preferences: pensieve_studio::preferences::UiPreferences,
    recovery_prompt: Option<RecoveryPrompt>,
    recovery_bypass: Option<PathBuf>,
    busy_prompt: Option<BusyPrompt>,
    media_prompt: Option<MediaPrompt>,
    media_picker: bool,
    media_request: Option<pensieve_studio::dialogs::Request>,
    media_undo: Vec<MediaReconnectCommand>,
    media_redo: Vec<MediaReconnectCommand>,
    history_timeline: HistoryTimeline,
    #[cfg(test)]
    _metal_test_lock: MetalTestLock,
}

#[cfg(test)]
struct MetalTestLock {
    _file: std::fs::File,
    _process: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl MetalTestLock {
    fn acquire() -> Self {
        static PROCESS_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let process = PROCESS_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let path = std::env::temp_dir().join("pensieve-studio-metal.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap_or_else(|error| panic!("cannot open Studio Metal test lock: {error}"));
        file.lock()
            .unwrap_or_else(|error| panic!("cannot lock Studio Metal test lock: {error}"));
        Self {
            _file: file,
            _process: process,
        }
    }
}

#[cfg(test)]
impl Drop for MetalTestLock {
    fn drop(&mut self) {
        let _ = self._file.unlock();
    }
}

struct StudioDocument {
    document: Document,
    history_bytes_cache: usize,
    history_entry_bytes: std::collections::BTreeMap<usize, usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GizmoTool {
    Translate,
    Rotate,
    Scale,
}

#[derive(Clone, Debug)]
enum ViewportDrag {
    Gizmo {
        node: pensieve_application::viewer::SceneNodeId,
        modifier: pensieve_scene::modifiers::ModifierId,
        handle: pensieve_viewport::gizmo::Handle,
        space: pensieve_viewport::gizmo::GizmoSpace,
        size: f64,
        start: pensieve_viewport::Ray,
        initial: pensieve_scene::modifiers::Modifier,
        current: pensieve_scene::modifiers::Modifier,
        snap: Option<f64>,
        fine: bool,
    },
    Crop {
        node: pensieve_application::viewer::SceneNodeId,
        modifier: pensieve_scene::modifiers::ModifierId,
        handle: pensieve_viewport::crop::CropHandle,
        start: pensieve_viewport::Ray,
        initial: pensieve_scene::modifiers::Modifier,
        current: pensieve_scene::modifiers::Modifier,
    },
}

#[derive(Clone, Copy, Debug)]
enum PointerHit {
    Gizmo {
        modifier: pensieve_scene::modifiers::ModifierId,
        handle: pensieve_viewport::gizmo::Handle,
        transform: pensieve_scene::modifiers::Transform,
    },
    Crop {
        modifier: pensieve_scene::modifiers::ModifierId,
        handle: pensieve_viewport::crop::CropHandle,
        volume: pensieve_scene::modifiers::CropVolume,
    },
}

#[derive(Clone)]
struct ModifierPreview {
    node: pensieve_application::viewer::SceneNodeId,
    modifier: pensieve_scene::modifiers::ModifierId,
    value: pensieve_scene::modifiers::Modifier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HistoryKind {
    Scene,
    Editor,
    Media,
}

#[derive(Default)]
struct HistoryTimeline {
    undo: Vec<HistoryKind>,
    redo: Vec<HistoryKind>,
}

impl HistoryTimeline {
    fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }

    fn seed_editor(&mut self, count: usize) {
        self.undo
            .extend(std::iter::repeat_n(HistoryKind::Editor, count));
        self.redo.clear();
    }

    fn record(&mut self, kind: HistoryKind) {
        self.undo.push(kind);
        self.redo.clear();
    }

    fn next(&self, undo: bool) -> Option<HistoryKind> {
        if undo {
            self.undo.last().copied()
        } else {
            self.redo.last().copied()
        }
    }

    fn complete(&mut self, undo: bool, kind: HistoryKind) -> bool {
        let (from, to) = if undo {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        if from.last().copied() != Some(kind) {
            return false;
        }
        from.pop();
        to.push(kind);
        true
    }

    fn undo_len(&self) -> usize {
        self.undo.len()
    }

    fn redo_len(&self) -> usize {
        self.redo.len()
    }

    fn is_empty(&self) -> bool {
        self.undo.is_empty() && self.redo.is_empty()
    }
}

impl StudioDocument {
    fn from_viewer(studio: &Studio) -> Result<Self, String> {
        let scene = studio.viewer_scene();
        let points = scene
            .versions()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|version| {
                let host = studio
                    .viewer
                    .resolve(version)
                    .map_err(|error| error.to_string())?;
                let snapshot = host
                    .points()
                    .snapshot_at(version)
                    .map_err(|error| format!("{error:?}"))?;
                pensieve_scene::AssetPoints::restore(snapshot)
                    .map(Arc::new)
                    .map_err(|error| format!("{error:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Document::new(scene, points)
            .map(|document| {
                let (history_bytes_cache, history_entry_bytes) =
                    Self::calculate_history_bytes(&document);
                Self {
                    document,
                    history_bytes_cache,
                    history_entry_bytes,
                }
            })
            .map_err(|error| error.to_string())
    }

    fn sync_viewer(
        &mut self,
        scene: Scene,
        points: impl IntoIterator<Item = Arc<pensieve_scene::AssetPoints>>,
    ) -> Result<ReplaceReport, String> {
        let report = self
            .document
            .sync_scene_report(scene, points)
            .map_err(|error| error.to_string())?;
        self.refresh_history_bytes();
        Ok(report)
    }

    fn history_bytes(&self) -> usize {
        self.history_bytes_cache
    }

    fn calculate_history_bytes(
        document: &Document,
    ) -> (usize, std::collections::BTreeMap<usize, usize>) {
        let entries = document
            .history()
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                (
                    index + 1,
                    serde_json::to_vec(entry).map_or(0, |bytes| bytes.len()),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        (entries.values().sum(), entries)
    }

    fn refresh_history_bytes(&mut self) {
        let (total, entries) = Self::calculate_history_bytes(&self.document);
        self.history_bytes_cache = total;
        self.history_entry_bytes = entries;
    }
}

impl Studio {
    pub(crate) fn new(
        owner: Handles,
        renderer: Renderer,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        #[cfg(test)]
        let metal_test_lock = MetalTestLock::acquire();
        let gpu = Gpu::register(owner.clone())?;
        renderer
            .write()
            .callback_resources
            .insert(RendererOwner(owner.clone()));
        let (brush, preview) = BrushViewer::attach(&gpu)?;
        let assets = brush.assets(&gpu);
        let telemetry = telemetry::sampler_for_gpu(&gpu);
        let image = pensieve_ui::register_viewport(&mut renderer.write(), preview.startup());
        let viewer = Viewer::new(gpu);
        Ok(Self {
            owner,
            renderer,
            brush,
            scene_bridge: scene_bridge::SceneBridge::new(&viewer),
            merge_history: MergeHistory::new(&viewer),
            viewer,
            pending: Default::default(),
            viewport: Default::default(),
            loading_card: None,
            budget_recovery_rect: None,
            budget_recovery: None,
            selecting: false,
            selection_tool: pensieve_ui::selection::SelectionTool::Click,
            selections: Default::default(),
            pending_selection_restore: Default::default(),
            shell: Default::default(),
            targets: Default::default(),
            telemetry,
            presented: Default::default(),
            presented_scene: None,
            compact_scene: false,
            crop_wireframe: true,
            actions: None,
            project: std::env::args_os()
                .skip(1)
                .map(PathBuf::from)
                .find(|p| p.extension().is_some_and(|ext| ext == "pensieve"))
                .map(|p| pensieve_ui::project::Desktop::startup(&p)),
            asset_panel: Default::default(),
            released_assets: Vec::new(),
            released_project_id: None,
            run_cards_cache: None,
            run_selected: None,
            replace_confirmation: None,
            shared_toast: None,
            reimport_picker: None,
            queued_reimport: None,
            loading_reimport: None,
            assets_open: false,
            inspection: None,
            photos: None,
            work_panel: None,
            result: None,
            save_as: String::new(),
            save_sog_as: String::new(),
            sog_version: 3,
            export_status: None,
            leaving: None,
            export: None,
            overwrite: None,
            save_as_confirmation: None,
            editor: None,
            editor_document: None,
            modifier_preview: None,
            viewport_drag: None,
            pending_pointer_events: Vec::new(),
            gizmo_tool: GizmoTool::Translate,
            gizmo_space: pensieve_viewport::gizmo::GizmoSpace::World,
            editor_escape: false,
            evaluated_instances: Default::default(),
            training: None,
            input: None,
            read_only_override: false,
            last_dispatched_read_only: false,
            exit_guard: Default::default(),
            close_approved: false,
            save_in_flight: false,
            controls: Default::default(),
            hud: Default::default(),
            viewport_rect: None,
            active: None,
            #[cfg(test)]
            sampled: None,
            #[cfg(test)]
            sampled_request: None,
            #[cfg(test)]
            sampled_training: None,
            checkpoint_write_failure: false,
            preview,
            assets,
            load: None,
            interval: Duration::ZERO,
            path: None,
            next: 1,
            error: None,
            notice: None,
            toast: None,
            dialogs: Default::default(),
            rejected_import: None,
            #[cfg(test)]
            test_picker: None,
            dialog_active: false,
            dialog_card: None,
            project_picker: None,
            drop_preview: None,
            fit_after_load: false,
            welcome_action: None,
            recent_relocation: None,
            migration_candidate: None,
            image,
            completed: Arc::default(),
            preferences: Default::default(),
            recovery_prompt: None,
            recovery_bypass: None,
            busy_prompt: None,
            media_prompt: None,
            media_picker: false,
            media_request: None,
            media_undo: Vec::new(),
            media_redo: Vec::new(),
            history_timeline: HistoryTimeline::default(),
            #[cfg(test)]
            _metal_test_lock: metal_test_lock,
            document: Default::default(),
            preference_file: None,
            fonts: Default::default(),
        })
    }

    /// Enter Edit Run inside the Studio shell while retaining the live scene
    /// presentation state. The editor worker owns its checkpoint lease, while
    /// the shell keeps the camera and scene selection as the single UI state.
    pub(crate) fn open_editor(&mut self) {
        if self.editor.is_some() {
            return;
        }
        if self.editor_document.is_none()
            && self.viewer.project().is_some()
            && let Ok(document) = StudioDocument::from_viewer(self)
        {
            self.editor_document = Some(document);
        }
        self.editor = Some(Default::default());
    }

    pub(super) fn synthetic_training_available() -> bool {
        pensieve_brush::capabilities().training.is_ok()
    }

    fn open_work_panel(&mut self, panel: WorkPanel) {
        let resumed_training = panel == WorkPanel::Training && self.training.is_some();
        let panel = if panel == WorkPanel::Training
            && !Self::synthetic_training_available()
            && !resumed_training
        {
            WorkPanel::Photos
        } else {
            panel
        };
        match panel {
            WorkPanel::Photos => {
                self.photos.get_or_insert_default();
            }
            WorkPanel::Training => {
                self.training.get_or_insert_default();
            }
            WorkPanel::Inspection => {
                self.inspection.get_or_insert_default();
            }
        }
        self.work_panel = Some(panel);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn open_training_panel_for_test(&mut self) {
        self.open_work_panel(WorkPanel::Training);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn is_photos_panel_open_for_test(&self) -> bool {
        self.work_panel == Some(WorkPanel::Photos) && self.photos.is_some()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn is_synthetic_training_open_for_test(&self) -> bool {
        self.work_panel == Some(WorkPanel::Training) || self.training.is_some()
    }

    fn active_work_panel(&self) -> bool {
        self.work_panel.is_some()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn editor_open(&self) -> bool {
        self.editor.is_some()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn editor_selection_count(&self, node: SceneNodeId) -> usize {
        self.selections
            .get(&node)
            .map(|selection| selection.selected_ids(node).len())
            .unwrap_or_default()
    }

    fn selected_ids_for_view(
        &self,
    ) -> std::collections::BTreeMap<
        pensieve_application::viewer::SceneNodeId,
        std::collections::BTreeSet<pensieve_scene::StablePointId>,
    > {
        let mut selected = self
            .selections
            .iter()
            .map(|(&node, selection)| (node, selection.selected_ids(node)))
            .collect::<std::collections::BTreeMap<_, _>>();
        if let Some(document) = &self.editor_document {
            for row in self.viewer.rows() {
                if let Ok(state) = document.document.live().editor(row.id.0) {
                    selected
                        .entry(row.id)
                        .or_default()
                        .extend(state.selected.iter().copied());
                }
            }
        }
        selected.retain(|_, ids| !ids.is_empty());
        selected
    }

    fn has_selected_points_for_view(&self) -> bool {
        self.selected_ids_for_view()
            .values()
            .any(|ids| !ids.is_empty())
    }

    /// Publish the current per-instance evaluation view once per PointVersion.
    /// Sibling nodes sharing one source version receive the same immutable
    /// snapshot Arc, while each node keeps its own publication and selection
    /// identity in the Studio frame.
    fn refresh_evaluated_instances(
        &mut self,
        nodes: impl IntoIterator<Item = pensieve_application::viewer::SceneNodeId>,
    ) -> Result<(), String> {
        let nodes = nodes.into_iter().collect::<std::collections::BTreeSet<_>>();
        self.evaluated_instances
            .retain(|node, _| nodes.contains(node));
        if self.editor_document.is_none() {
            self.editor_document = Some(StudioDocument::from_viewer(self)?);
        }
        let scene = self.viewer_scene();
        let known = self
            .editor_document
            .as_ref()
            .ok_or("Studio document is unavailable")?;
        let points = scene
            .versions()
            .filter_map(|version| {
                if known.document.points(version).is_ok() {
                    return None;
                }
                let host = self.viewer.resolve(version).ok()?;
                let snapshot = host.points().snapshot_at(version).ok()?;
                pensieve_scene::AssetPoints::restore(snapshot)
                    .ok()
                    .map(Arc::new)
            })
            .collect::<Vec<_>>();
        let bridge = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?;
        let replacement = bridge.sync_viewer(scene, points)?;
        if replacement.cleared_modifiers > 0 || replacement.cleared_selection > 0 {
            self.notice = Some(
                pensieve_ui::i18n::format(
                    "asset.replace_cleared",
                    self.preferences.language,
                    &[
                        (
                            "modifiers",
                            &replacement.preserved_global_modifiers.to_string(),
                        ),
                        ("cleared", &replacement.cleared_modifiers.to_string()),
                        ("selection", &replacement.cleared_selection.to_string()),
                    ],
                )
                .unwrap(),
            );
        }
        let evaluated = bridge
            .document
            .evaluate_instances(nodes.iter().map(|node| node.0))
            .map_err(|error| error.to_string())?;
        let active_preview_node = self
            .viewport_drag
            .as_ref()
            .map(|drag| match drag {
                ViewportDrag::Gizmo { node, .. } | ViewportDrag::Crop { node, .. } => *node,
            })
            .or_else(|| self.modifier_preview.as_ref().map(|preview| preview.node));
        for (node, scene) in evaluated {
            let keep = active_preview_node == Some(node)
                || self.evaluated_instances.get(&node).is_some_and(|old| {
                    old.source_version() == scene.source_version()
                        && old.stack_version() == scene.stack_version()
                });
            if !keep {
                self.evaluated_instances.insert(node, scene);
            }
        }
        Ok(())
    }

    fn apply_active_preview_instances(&mut self) {
        let active = self
            .viewport_drag
            .as_ref()
            .map(|drag| match drag {
                ViewportDrag::Gizmo {
                    node,
                    modifier,
                    current,
                    ..
                }
                | ViewportDrag::Crop {
                    node,
                    modifier,
                    current,
                    ..
                } => (*node, *modifier, current.clone()),
            })
            .or_else(|| {
                self.modifier_preview
                    .as_ref()
                    .map(|preview| (preview.node, preview.modifier, preview.value.clone()))
            });
        let Some((node, modifier, value)) = active else {
            return;
        };
        if !self.evaluated_instances.contains_key(&node)
            && let Some(scene) = self.preview_modifier_evaluation(node, modifier, &value)
        {
            self.evaluated_instances.insert(node, Arc::new(scene));
        }
    }

    fn sync_editor_selection(
        &mut self,
        node: pensieve_application::viewer::SceneNodeId,
        ids: std::collections::BTreeSet<pensieve_scene::StablePointId>,
    ) {
        // Clean-mode point selection is a transient viewport state. Keep its
        // own GPU bitmap and selection history so Cmd+Z does not dirty the
        // project document or consume the modifier history stream.
        if self.input.as_ref().is_some_and(|dispatch| {
            matches!(
                dispatch.context.mode,
                pensieve_ui::commands::Mode::Clean | pensieve_ui::commands::Mode::Inspect
            )
        }) {
            return;
        }
        let Some(bridge) = &mut self.editor_document else {
            return;
        };
        let current = bridge
            .document
            .live()
            .editor(node.0)
            .map(|state| state.selected.clone())
            .unwrap_or_default();
        if current != ids && bridge.document.select(node.0, ids).is_ok() {
            bridge.refresh_history_bytes();
        }
    }

    fn apply_pending_selection_restore(&mut self, node: pensieve_application::viewer::SceneNodeId) {
        if !self.pending_selection_restore.contains(&node) {
            return;
        }
        let Some(ids) = self
            .editor_document
            .as_ref()
            .and_then(|document| document.document.live().editor(node.0).ok())
            .map(|state| state.selected.clone())
        else {
            self.pending_selection_restore.remove(&node);
            return;
        };
        let Some(selection) = self.selections.get_mut(&node) else {
            return;
        };
        match selection.restore_ids_if_ready(self.viewer.gpu(), node, &ids) {
            Ok(true) => {
                self.pending_selection_restore.remove(&node);
            }
            Ok(false) => {}
            Err(error) => {
                self.pending_selection_restore.remove(&node);
                self.error = Some(error.to_string());
            }
        }
    }

    fn close_editor(&mut self, ctx: &egui::Context) {
        if self.editor.is_some() {
            self.editor = None;
        } else if self.editor_document.is_none() {
            return;
        }
        // Edit Run owns its worker connection and the point viewport owns a
        // double buffer plus selection lease. Release both at the boundary,
        // while leaving the latest Studio camera and tree selection intact.
        for selection in self.selections.values_mut() {
            selection.suspend();
        }
        self.viewport.suspend();
        ctx.request_repaint();
    }

    pub(crate) fn load_preferences(&mut self, path: PathBuf, ctx: &egui::Context) {
        use pensieve_studio::preferences::{PreferenceIssue, UiPreferences};
        let load = UiPreferences::load(&path);
        self.shell.warning = match load.issue {
            Some(PreferenceIssue::Invalid) => Some("error.preference_invalid"),
            Some(PreferenceIssue::Unreadable) => Some("error.preference_unreadable"),
            _ => None,
        };
        self.preference_file = Some(path);
        self.preferences = load.preferences;
        if self
            .viewer
            .gpu()
            .change_budget(self.preferences.budget)
            .is_err()
        {
            self.preferences.budget = pensieve_gpu::Budget::Standard;
            self.shell.warning = Some("top.vram_budget_failed");
        }
        self.telemetry.invalidate();
        self.hud.overlays = self.preferences.overlays;
        if let Some(d) = &mut self.input {
            d.grid = self.preferences.overlays.grid;
        }
        self.shell.chrome.layout.widths = [
            self.preferences.left_panel_width,
            self.preferences.right_panel_width,
        ];
        ctx.set_zoom_factor(self.preferences.interface_scale);
        self.set_language(ctx, self.preferences.language);
    }

    // The raw hook runs before workspace snapshots its preferences. Persist
    // both shortcut and card edits here, at their common change boundary.
    fn update_overlays(&mut self, overlays: pensieve_ui::hud::Overlays) {
        self.hud.overlays = overlays;
        if let Some(dispatch) = &mut self.input {
            dispatch.grid = overlays.grid;
        }
        if self.preferences.overlays != overlays {
            self.preferences.overlays = overlays;
            if let Some(path) = &self.preference_file
                && self.preferences.save(path).is_err()
            {
                self.shell.warning = Some("error.preference_write");
            }
        }
    }

    // jobs::Panel is an anchored foreground Area created before the docks.
    // Translate its entire egui layer (paint AND hit testing) when the final
    // viewport becomes known, and guard the same global rect next batch.
    fn position_loading_card(&mut self, ctx: &egui::Context, viewport: egui::Rect) {
        let layer =
            egui::LayerId::new(egui::Order::Foreground, egui::Id::new("jobs-floating-card"));
        let delta = self.floating_rect().map_or(egui::Vec2::ZERO, |card| {
            // With a short viewport (e.g. an open animation drawer), keep
            // the popup column free, including when it opens this frame.
            let inset = if viewport.height() < card.height() + 328.
                && viewport.width() >= card.width() + 324.
            {
                244.
            } else {
                12.
            };
            viewport.right_bottom() - egui::vec2(inset, 12.) - card.right_bottom()
        });
        ctx.set_transform_layer(layer, egui::emath::TSTransform::from_translation(delta));
        self.loading_card = self.floating_rect().map(|r| r.translate(delta));
    }

    fn set_language(&mut self, ctx: &egui::Context, language: pensieve_ui::i18n::Language) {
        self.preferences.language = self.fonts.apply(ctx, language);
        if language != self.preferences.language {
            self.shell.warning = Some("error.font_unavailable");
        }
        ctx.request_repaint();
    }

    fn suspend_selection(&mut self) {
        if let Some(node) = self.active
            && let Some(tool) = self.selections.get_mut(&node)
        {
            tool.suspend();
        }
    }

    fn clear_stale_point_selections(&mut self) {
        let stale = self
            .selections
            .iter()
            .filter_map(|(&node, selection)| {
                let current = self.viewer.target(node).ok().map(|target| target.expected);
                (current != selection.source_version()).then_some(node)
            })
            .collect::<Vec<_>>();
        for node in stale {
            if let Some(selection) = self.selections.get_mut(&node) {
                selection.suspend();
            }
            self.selections.remove(&node);
        }
    }

    fn clear_asset_feedback(&mut self) {
        self.shared_toast = None;
        if self
            .shell
            .warning
            .is_some_and(|key| key.starts_with("asset."))
        {
            self.shell.warning = None;
        }
    }

    fn asset_target(&self) -> Option<Target> {
        self.viewer
            .selected()
            .filter(|id| self.targets.selected().len() == 1 && self.targets.active() == Some(*id))
            .and_then(|id| self.viewer.target(id).ok())
    }

    fn asset_blocked(&self) -> Option<&'static str> {
        if self.viewer.training_unlocked() {
            Some("asset.lock")
        } else if self.scene_read_only() {
            Some("project.readonly_hint")
        } else if self.document.saving.is_some() {
            Some("project.busy")
        } else if self.shell.busy || self.dialog_active || !self.pending.is_empty() {
            Some("project.import_busy")
        } else {
            None
        }
    }

    fn asset_error_key(error: &scene_bridge::SceneBridgeError) -> &'static str {
        use scene_bridge::SceneBridgeError::*;
        match error {
            ReadOnly => "project.readonly_hint",
            StaleTarget | MissingNode(_) | NoScene => "asset.stale",
            Unavailable => "asset.metadata_hint",
            Unlocked => "asset.lock",
            NoOp => "asset.same",
            _ => "asset.failed",
        }
    }

    fn remount_error_key(error: &ProjectError) -> &'static str {
        match error {
            ProjectError::Io(error) if error.kind() == std::io::ErrorKind::NotFound => {
                "project.remount_source_missing"
            }
            ProjectError::Invalid(reason)
                if reason.contains("missing")
                    || reason.contains("not found")
                    || reason.contains("scene asset")
                    || reason.contains("asset version") =>
            {
                "project.remount_source_missing"
            }
            ProjectError::Invalid(reason)
                if reason.contains("checksum")
                    || reason.contains("manifest")
                    || reason.contains("Gaussian")
                    || reason.contains("chunk") =>
            {
                "project.remount_checksum_failed"
            }
            _ => "project.remount_failed",
        }
    }

    fn open_error_key(error: &ProjectError) -> &'static str {
        match error {
            ProjectError::Invalid(reason)
                if reason.contains("remount source missing")
                    || reason.contains("scene asset")
                    || reason.contains("asset version") =>
            {
                "project.remount_source_missing"
            }
            ProjectError::Invalid(reason)
                if reason.contains("checksum")
                    || reason.contains("manifest")
                    || reason.contains("Gaussian")
                    || reason.contains("chunk") =>
            {
                "project.remount_checksum_failed"
            }
            _ => "project.open_failed",
        }
    }

    fn remount_asset(&mut self, version: pensieve_scene::PointVersion) -> Result<(), ProjectError> {
        let (snapshot, parent, sources) = {
            let project = self
                .document
                .mounted
                .as_ref()
                .and_then(|mounted| mounted.lease.as_ref())
                .ok_or(ProjectError::Invalid("project lease missing"))?;
            let asset = project.gaussian_asset(version)?;
            let snapshot = asset
                .points
                .snapshot_at(version)
                .map_err(|_| ProjectError::Invalid("Gaussian asset history missing"))?;
            let lineage = asset.index.lineage;
            let sources = if lineage.sources.is_empty() {
                lineage.parent_version.into_iter().collect()
            } else {
                lineage
                    .sources
                    .iter()
                    .map(|source| source.version)
                    .collect()
            };
            (snapshot, lineage.parent_version, sources)
        };
        self.preflight_snapshot_budget(std::slice::from_ref(&snapshot))?;
        let resident = self
            .viewer
            .gpu()
            .asset_store()
            .get(version.asset)
            .is_some_and(|host| host.points().version() == version);
        if !resident {
            if self.viewer.gpu().asset_store().get(version.asset).is_some() {
                return Err(ProjectError::Invalid("GPU asset version conflict"));
            }
            self.upload_persisted_snapshot(version, snapshot)?;
        }
        if let Err(error) = self.viewer.remount_asset(version, parent, sources) {
            if !resident {
                let _ = self.viewer.gpu().release_asset(version.asset);
                self.viewer.collect_released_assets();
            }
            return Err(ProjectError::Invalid(match error {
                pensieve_gpu::AssetError::Missing(_) => "GPU asset missing after remount",
                _ => "GPU asset remount failed",
            }));
        }
        self.released_assets
            .retain(|asset| asset.version != version);
        if self.released_assets.is_empty() {
            self.released_project_id = None;
        }
        if let Some(mounted) = self.document.mounted.as_mut()
            && let Some(Ok(cards)) = &mut mounted.catalog
            && let Some(card) = cards.iter_mut().find(|card| card.version == version)
        {
            card.state = self
                .viewer
                .asset_cards()
                .into_iter()
                .find(|candidate| candidate.version == version)
                .map_or(
                    pensieve_application::viewer::AssetState::Available,
                    |card| card.state,
                );
        }
        Ok(())
    }

    fn asset_action(&mut self, action: AssetAction, ctx: &egui::Context) {
        self.scene_bridge.set_read_only(self.scene_read_only());
        if let Some(reason) = self.asset_blocked() {
            self.shell.warning = Some(reason);
            return;
        }
        self.clear_asset_feedback();
        if let AssetAction::Replace(target, _) | AssetAction::Reimport(target) = action
            && self.asset_target() != Some(target)
        {
            self.shell.warning = Some("asset.stale");
            return;
        }
        if let AssetAction::Replace(target, version) = action
            && self.replace_confirmation != Some((target, version))
        {
            self.replace_confirmation = Some((target, version));
            ctx.request_repaint();
            return;
        }
        if matches!(action, AssetAction::Replace(..)) {
            self.replace_confirmation = None;
        }
        let replaces_points =
            matches!(action, AssetAction::Replace(..) | AssetAction::Reimport(..));
        let history_before = self.scene_bridge.cursor();
        let mut remount_failure = None;
        let result = match action {
            AssetAction::Instantiate(version) => self
                .scene_bridge
                .instantiate(&mut self.viewer, version)
                .map(|_| {
                    use pensieve_application::viewer::{IMPORTS_ROOT, SCENE_ROOT};
                    self.targets.adopt_viewer_selection(&self.viewer);
                    self.shell.collapsed_groups.remove(&SCENE_ROOT);
                    self.shell.collapsed_groups.remove(&IMPORTS_ROOT);
                    let name = self.viewer.selected_asset().unwrap().name;
                    self.shared_toast =
                        Some((name.into(), Instant::now() + Duration::from_secs(3)));
                }),
            AssetAction::Replace(target, version) => {
                self.scene_bridge.replace(&mut self.viewer, target, version)
            }
            AssetAction::Reimport(target) => self
                .scene_bridge
                .validate_target(&self.viewer, target)
                .map(|()| {
                    self.reimport_picker = Some(target);
                    self.welcome_action = Some(pensieve_ui::WelcomeAction::Card(
                        pensieve_ui::WelcomeCard::Model,
                    ));
                }),
            AssetAction::Reload(version) => self.remount_asset(version).map_err(|error| {
                remount_failure = Some(Self::remount_error_key(&error));
                scene_bridge::SceneBridgeError::Gpu(error.to_string())
            }),
        };
        if result.is_ok() && self.scene_bridge.cursor() > history_before {
            self.note_history_operation(HistoryKind::Scene);
        }
        if let Err(error) = result {
            self.shell.warning =
                Some(remount_failure.unwrap_or_else(|| Self::asset_error_key(&error)));
        } else if replaces_points {
            self.clear_stale_point_selections();
            let nodes = self
                .viewer
                .rows()
                .into_iter()
                .filter_map(|row| {
                    (row.effective && matches!(row.node.kind, NodeKind::Instance(_)))
                        .then_some(row.id)
                })
                .collect::<Vec<_>>();
            if let Err(error) = self.refresh_evaluated_instances(nodes) {
                self.error = Some(error);
            }
        }
        ctx.request_repaint();
    }

    fn replace_confirmation_modal(&mut self, ctx: &egui::Context) {
        let Some((target, version)) = self.replace_confirmation else {
            return;
        };
        let mut accept = false;
        let mut cancel = false;
        egui::Modal::new(egui::Id::new("studio.asset-replace-confirm")).show(ctx, |ui| {
            ui.heading(self.tr("asset.replace_confirm_title"));
            ui.label(self.tr("asset.replace_confirm_body"));
            ui.horizontal(|ui| {
                if ui.button(self.tr("asset.replace_confirm_accept")).clicked() {
                    accept = true;
                }
                if ui.button(self.tr("action.close")).clicked() {
                    cancel = true;
                }
            });
        });
        if cancel {
            self.replace_confirmation = None;
        } else if accept {
            self.asset_action(AssetAction::Replace(target, version), ctx);
        }
    }

    fn merge_selected(&mut self) -> Result<(), String> {
        let nodes = self
            .targets
            .selected()
            .iter()
            .copied()
            .filter(|node| self.viewer.target(*node).is_ok())
            .collect::<Vec<_>>();
        if nodes.len() < 2 {
            return Err(self.tr("scene.menu.merge_hint").to_owned());
        }
        if self.editor_document.is_none() {
            self.editor_document = Some(StudioDocument::from_viewer(self)?);
        }
        self.refresh_evaluated_instances(nodes.iter().copied())?;

        let mut schedulers = Vec::with_capacity(nodes.len());
        let mut leases = Vec::with_capacity(nodes.len());
        let mut frames = Vec::with_capacity(nodes.len());
        for node in &nodes {
            let version = self
                .viewer
                .target(*node)
                .map_err(|error| error.to_string())?
                .expected;
            let mut scheduler = pensieve_application::editing::EditScheduler::published(
                self.viewer
                    .resolve(version)
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
            let request = scheduler
                .request_edit(pensieve_application::editing::EditKind::Select)
                .map_err(|error| error.to_string())?;
            scheduler
                .confirm_pause(request)
                .map_err(|error| error.to_string())?;
            let lease = scheduler
                .acquire(request)
                .map_err(|error| error.to_string())?;
            let frame = scheduler.preview().map_err(|error| error.to_string())?;
            schedulers.push(scheduler);
            leases.push(lease);
            frames.push(frame);
        }

        let document_id = self
            .viewer
            .project()
            .ok_or("Studio scene is unavailable")?
            .scene_id()
            .0;
        let mut histories = Vec::with_capacity(nodes.len());
        for (index, node) in nodes.iter().enumerate() {
            let version = self
                .viewer
                .target(*node)
                .map_err(|error| error.to_string())?
                .expected;
            let state = self
                .editor_document
                .as_ref()
                .ok_or("Studio document is unavailable")?
                .document
                .live()
                .editor(node.0)
                .map_err(|error| error.to_string())?
                .clone();
            histories.push(
                EditCommandHistory::bind_with_state(
                    &schedulers[index],
                    leases[index],
                    &frames[index],
                    self.viewer.gpu(),
                    EditCommandTarget {
                        document_id,
                        asset: version.asset,
                        instance: *node,
                    },
                    state,
                )
                .map_err(|error| error.to_string())?,
            );
        }

        let mut inputs = Vec::with_capacity(nodes.len());
        for (index, node) in nodes.iter().enumerate() {
            let expected = self
                .viewer
                .merge_target(*node)
                .map_err(|error| error.to_string())?;
            let scene = self
                .evaluated_instances
                .get(node)
                .cloned()
                .ok_or("missing evaluated merge input")?;
            inputs.push(
                histories[index]
                    .merge_input(
                        &schedulers[index],
                        leases[index],
                        &frames[index],
                        expected,
                        scene,
                    )
                    .map_err(|error| error.to_string())?,
            );
        }

        let mut asset = AssetId(self.next);
        while self.viewer.versions().contains_key(&asset) {
            self.next = self.next.checked_add(1).ok_or("asset IDs exhausted")?;
            asset = AssetId(self.next);
        }
        self.next = self.next.checked_add(1).ok_or("asset IDs exhausted")?;
        self.merge_history
            .execute(&mut self.viewer, &self.brush, asset, &inputs)
            .map_err(|error| error.to_string())?;
        let document = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?;
        if let Err(error) = document.document.record_merge(&self.viewer) {
            let rollback = self
                .merge_history
                .undo(&mut self.viewer)
                .map_err(|rollback| format!("{error}; merge rollback failed: {rollback}"))?;
            if !rollback {
                return Err(format!("{error}; merge rollback made no change"));
            }
            return Err(error.to_string());
        }
        document.refresh_history_bytes();
        self.note_history_operation(HistoryKind::Editor);
        self.evaluated_instances.clear();
        self.targets.adopt_viewer_selection(&self.viewer);
        self.restore_document_selections();
        Ok(())
    }

    fn budget_recovery_failure(
        &mut self,
        detail: pensieve_gpu::OverBudget,
        resource: &'static str,
        stage: pensieve_application::loading::Stage,
        target: Option<Target>,
    ) {
        let source = self.path.clone().unwrap_or_default();
        if self.shell.budget_recovery_seen {
            return;
        }
        self.shell.budget_recovery_seen = true;
        self.shell.warning = None;
        self.budget_recovery = Some(BudgetRecoveryState {
            requested: detail.requested,
            available: detail.available,
            limit: detail.limit,
            resource,
            stage,
            source,
            target,
            visible: true,
            retry_locked: false,
            photo_training: false,
            custom_budget: self.viewer.gpu().ledger().budget().bytes().to_string(),
            released_bytes: None,
            status: None,
        });
    }

    pub(super) fn photo_budget_recovery(&mut self) {
        if self
            .budget_recovery
            .as_ref()
            .is_some_and(|recovery| recovery.visible)
        {
            return;
        }
        let ledger = self.viewer.gpu().ledger().snapshot();
        let limit = self.viewer.gpu().ledger().budget().bytes();
        self.shell.budget_recovery_seen = true;
        self.budget_recovery = Some(BudgetRecoveryState {
            requested: 0,
            available: limit.saturating_sub(ledger.active.saturating_add(ledger.reserved)),
            limit,
            resource: "GPU",
            stage: pensieve_application::loading::Stage::Uploading,
            source: PathBuf::new(),
            target: None,
            visible: true,
            retry_locked: false,
            photo_training: true,
            custom_budget: limit.to_string(),
            released_bytes: None,
            status: None,
        });
    }

    fn finish_budget_recovery_retry(&mut self, status: String) {
        if let Some(recovery) = &mut self.budget_recovery
            && recovery.retry_locked
        {
            recovery.retry_locked = false;
            recovery.visible = false;
            recovery.status = Some(status);
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_arm_real_budget_load(&mut self) {
        self.budget_recovery = None;
        self.shell.budget_recovery_seen = false;
        self.pending.clear();
        self.load = None;
        self.queued_reimport = None;
        self.loading_reimport = None;
        self.shell.budget_request = Some(Budget::Custom(Budget::STARTUP_BYTES));
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_queue_real_budget_load(&mut self, source: PathBuf) {
        self.pending.push_back(source);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_detach_selected_for_reclaim(&mut self) -> u64 {
        let node = *self
            .targets
            .selected()
            .iter()
            .next()
            .expect("selected node");
        self.scene_bridge
            .delete_many(&mut self.viewer, [node])
            .expect("detach selected node");
        self.scene_bridge = scene_bridge::SceneBridge::new(&self.viewer);
        self.viewer.gpu().reclaimable_bytes()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_trigger_budget_recovery(&mut self, source: PathBuf, keep_target: bool) {
        self.budget_recovery = None;
        self.shell.budget_recovery_seen = false;
        self.pending.clear();
        self.load = None;
        self.queued_reimport = None;
        self.loading_reimport = None;
        self.path = Some(source);
        let target = keep_target.then(|| self.asset_target()).flatten();
        self.budget_recovery_failure(
            pensieve_gpu::OverBudget {
                requested: 128,
                available: 32,
                limit: 64,
            },
            "GPU",
            pensieve_application::loading::Stage::Uploading,
            target,
        );
    }

    #[cfg(test)]
    #[allow(dead_code, clippy::type_complexity)]
    pub(crate) fn test_budget_recovery_snapshot(
        &self,
    ) -> Option<(bool, bool, usize, bool, Option<u64>, Option<String>)> {
        self.budget_recovery.as_ref().map(|recovery| {
            (
                recovery.visible,
                recovery.retry_locked,
                self.pending.len() + usize::from(self.load.is_some()),
                self.queued_reimport.is_some() || self.loading_reimport.is_some(),
                recovery.released_bytes,
                recovery.status.clone(),
            )
        })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_budget_recovery_reclaim(&mut self, ctx: &egui::Context) {
        self.budget_recovery_action(BudgetRecoveryAction::Reclaim, ctx);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_publish_asset(
        &mut self,
        asset: AssetId,
        seed: f32,
        points: usize,
    ) -> Result<(SceneNodeId, pensieve_application::viewer::PointVersion), String> {
        let mut transforms = Vec::with_capacity(points * 10);
        let mut sh = Vec::with_capacity(points * 3);
        for row in 0..points {
            let x = seed + row as f32 * 0.16;
            transforms.extend([
                x,
                0.,
                2. + row as f32 * 0.05,
                1.,
                0.,
                0.,
                0.,
                -1.8,
                -2.1,
                -2.3,
            ]);
            sh.extend([0.2 + seed, -0.1, 0.4]);
        }
        let model = PackedGaussians::from_parts(points, 1, transforms, sh, vec![0.3; points])
            .map_err(|error| format!("{error:?}"))?;
        let mut upload = self
            .brush
            .assets(self.viewer.gpu())
            .begin(asset, points, 1, points)
            .map_err(|error| error.to_string())?;
        upload
            .write(&model, || {})
            .map_err(|error| error.to_string())?;
        let version = upload
            .finish()
            .map_err(|error| error.to_string())?
            .publish()
            .map_err(|error| error.to_string())?;
        self.scene_bridge
            .import(&mut self.viewer, version, format!("source-{}", asset.0))
            .map_err(|error| error.to_string())?;
        self.targets.adopt_viewer_selection(&self.viewer);
        Ok((
            self.viewer.selected().ok_or("missing imported node")?,
            version,
        ))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_select_nodes(&mut self, nodes: &[SceneNodeId]) {
        self.targets.set_selected_for_tests(nodes.iter().copied());
        if let Some(id) = self.targets.active() {
            let _ = self.viewer.select(id);
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_merge_selected(
        &mut self,
    ) -> Result<pensieve_application::viewer::PointVersion, String> {
        self.merge_selected()?;
        let node = self.viewer.selected().ok_or("missing merged node")?;
        Ok(self
            .viewer
            .target(node)
            .map_err(|error| error.to_string())?
            .expected)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_shell_undo(&mut self) {
        self.execute_shell(pensieve_ui::commands::Command::Undo);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_shell_redo(&mut self) {
        self.execute_shell(pensieve_ui::commands::Command::Redo);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_request_replace(
        &mut self,
        target: Target,
        version: pensieve_application::viewer::PointVersion,
    ) -> bool {
        self.asset_action(
            AssetAction::Replace(target, version),
            &egui::Context::default(),
        );
        self.replace_confirmation == Some((target, version))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_add_local_replace_state(&mut self, node: SceneNodeId) -> Result<(), String> {
        if self.editor_document.is_none() {
            self.editor_document = Some(StudioDocument::from_viewer(self)?);
        }
        let document = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?;
        let target = document
            .document
            .target(node.0)
            .map_err(|error| error.to_string())?;
        document
            .document
            .modify(pensieve_editor::ModifierAdjustment::Add {
                target,
                node: pensieve_scene::modifiers::ModifierNode::new(
                    pensieve_scene::modifiers::ModifierId(1),
                    pensieve_scene::modifiers::Modifier::Hide,
                ),
                merge_key: None,
            })
            .map_err(|error| error.to_string())?;
        let mut local = pensieve_scene::modifiers::ModifierNode::new(
            pensieve_scene::modifiers::ModifierId(2),
            pensieve_scene::modifiers::Modifier::Hide,
        );
        local.scope =
            pensieve_scene::modifiers::ModifierScope::ids([pensieve_scene::StablePointId(1)]);
        let target = document
            .document
            .target(node.0)
            .map_err(|error| error.to_string())?;
        document
            .document
            .modify(pensieve_editor::ModifierAdjustment::Add {
                target,
                node: local,
                merge_key: None,
            })
            .map_err(|error| error.to_string())?;
        document
            .document
            .select(
                node.0,
                [pensieve_scene::StablePointId(1)].into_iter().collect(),
            )
            .map_err(|error| error.to_string())?;
        self.refresh_evaluated_instances([node])
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_editor_replace_state(&self, node: SceneNodeId) -> (usize, usize) {
        self.editor_document
            .as_ref()
            .and_then(|document| document.document.live().editor(node.0).ok())
            .map(|state| (state.modifiers.nodes().len(), state.selected.len()))
            .unwrap_or_default()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_invalidate_training_run_cache(&mut self) {
        self.invalidate_training_run_cache();
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_warning(&self) -> Option<&'static str> {
        self.shell.warning
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_error_is_none(&self) -> bool {
        self.error.is_none()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_editor_viewer_nodes_match(&self) -> bool {
        let Some(document) = &self.editor_document else {
            return false;
        };
        let left = &document.document.live().scene().nodes;
        let right = &self.viewer_scene().nodes;
        left.len() == right.len()
            && left.iter().all(|node| {
                right
                    .iter()
                    .find(|candidate| candidate.id == node.id)
                    .is_some_and(|candidate| {
                        let kind_matches = match (&node.kind, &candidate.kind) {
                            (Kind::Group, Kind::Group) | (Kind::CropVolume, Kind::CropVolume) => {
                                true
                            }
                            (Kind::Camera(left), Kind::Camera(right)) => left == right,
                            (Kind::Instance(left), Kind::Instance(right)) => {
                                left.version == right.version
                                    && left.tint == right.tint
                                    && left.opacity == right.opacity
                                    && left.enabled == right.enabled
                                    && left.stack_version == right.stack_version
                                    && left.modifiers == right.modifiers
                                    && left.mode == right.mode
                            }
                            _ => false,
                        };
                        node.parent == candidate.parent
                            && node.name == candidate.name
                            && kind_matches
                            && node.local == candidate.local
                            && node.visible == candidate.visible
                            && node.locked == candidate.locked
                    })
            })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_confirm_replace(
        &mut self,
        target: Target,
        version: pensieve_application::viewer::PointVersion,
    ) -> Result<(), String> {
        self.shell.warning = None;
        self.error = None;
        self.asset_action(
            AssetAction::Replace(target, version),
            &egui::Context::default(),
        );
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        if let Some(warning) = self.shell.warning {
            return Err(warning.to_owned());
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_asset_panel_texts(&mut self) -> Vec<String> {
        let cards = self.viewer.asset_cards();
        let language = self.preferences.language;
        let context = egui::Context::default();
        let mut panel = std::mem::take(&mut self.asset_panel);
        let output = context.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = panel.library(ui, &cards, language, "", None, None);
            });
        });
        self.asset_panel = panel;
        output
            .shapes
            .into_iter()
            .filter_map(|shape| match shape.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_prepare_harness(&mut self) {
        self.input = Some(Default::default());
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_open_project(&mut self, path: PathBuf) {
        self.open_document(path, &egui::Context::default());
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_mount_document(&mut self, path: PathBuf) {
        self.clear_document();
        self.mount_document(path);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_remount_current(&mut self, path: PathBuf) {
        self.mount_loaded(path);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_begin_project_save(&mut self, path: Option<PathBuf>) -> bool {
        self.begin_save(path, false, SaveSource::Manual)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_force_autosave_due(&mut self) {
        self.document.autosave_last = None;
        self.document.autosave_scene = None;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_cancel_project_save(&mut self) -> bool {
        self.cancel_save()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_project_saving(&self) -> bool {
        self.document.saving.is_some()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_project_failure(&self) -> Option<&'static str> {
        self.document.failure
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_project_external(&self) -> Option<bool> {
        self.document
            .mounted
            .as_ref()
            .map(|mounted| mounted.external)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_training_run_cards(&mut self) -> Result<Vec<RunCard>, String> {
        self.training_run_cards().map_err(|error| error.to_string())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_resumed_training_step(&self) -> Option<u32> {
        self.training
            .as_ref()
            .and_then(training::Workspace::resumed_checkpoint_step)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_stop_training_for_exit(&mut self) -> Result<(), &'static str> {
        self.training
            .as_mut()
            .map_or(Ok(()), training::Workspace::stop_for_exit)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_cancel_exit_tasks(&mut self) -> bool {
        self.cancel_exit_tasks()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_inject_checkpoint_write_failure(&mut self, enabled: bool) {
        self.checkpoint_write_failure = enabled;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_released_asset_count(&self) -> usize {
        self.released_assets.len()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_viewer_asset_count(&self) -> usize {
        self.viewer.asset_cards().len()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_recovery_prompt_candidates(&self) -> Option<usize> {
        self.recovery_prompt
            .as_ref()
            .map(|prompt| prompt.candidates.len())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_project_status(&self) -> ProjectStatus {
        self.project_status()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_project_progress(&self) -> Option<(&'static str, usize, usize)> {
        self.document.save_progress.map(|progress| {
            let phase = match progress.phase {
                SavePhase::Staging => "staging",
                SavePhase::Committing => "committing",
                SavePhase::Published => "published",
            };
            (phase, progress.completed_units, progress.total_units)
        })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_set_picker(&mut self, outcome: pensieve_studio::dialogs::Outcome) {
        self.test_picker = Some((outcome, Vec::new()));
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_picker_extensions(&self) -> Option<&[String]> {
        self.test_picker.as_ref().map(|(_, seen)| seen.as_slice())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_project_ledger(&self) -> [u64; 4] {
        let host = self.assets.cpu_ledger().snapshot();
        let gpu = self.viewer.gpu().ledger().snapshot();
        [host.active, host.reserved, gpu.active, gpu.reserved]
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_history_counts(&self) -> (usize, usize) {
        (
            self.history_timeline.undo_len(),
            self.history_timeline.redo_len(),
        )
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_add_group_history(&mut self) -> bool {
        match self.scene_bridge.new_group(&mut self.viewer) {
            Ok(_id) => {
                self.note_history_operation(HistoryKind::Scene);
                self.targets.adopt_viewer_selection(&self.viewer);
                true
            }
            Err(error) => {
                self.scene_error(error);
                false
            }
        }
    }

    /// Reconnect one mounted project's external media without mutating the
    /// project until every image and mask has an exact content-hash match.
    /// The successful mapping is retained as an undoable Studio transaction.
    pub(crate) fn reconnect_media_root(
        &mut self,
        root: &std::path::Path,
    ) -> Result<usize, ProjectError> {
        if self.scene_read_only() {
            return Err(ProjectError::Busy);
        }
        let root = root.canonicalize().map_err(ProjectError::from)?;
        if !root.is_dir() {
            return Err(ProjectError::Invalid("media root missing"));
        }
        fn files(root: &std::path::Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
            for entry in std::fs::read_dir(root)? {
                let entry = entry?;
                let path = entry.path();
                let kind = entry.file_type()?;
                if kind.is_dir() {
                    files(&path, out)?;
                } else if kind.is_file() {
                    out.push(path);
                }
            }
            Ok(())
        }
        let mut candidates = Vec::new();
        files(&root, &mut candidates).map_err(ProjectError::from)?;
        let mut by_hash: std::collections::BTreeMap<[u8; 32], Vec<PathBuf>> =
            std::collections::BTreeMap::new();
        for candidate in candidates {
            if let Ok(hash) = Project::media_sha256(&candidate) {
                by_hash.entry(hash).or_default().push(candidate);
            }
        }

        let (count, command) = {
            let mounted = self
                .document
                .mounted
                .as_mut()
                .ok_or(ProjectError::Invalid("project lease missing"))?;
            if mounted.reader {
                return Err(ProjectError::Busy);
            }
            let lease = mounted
                .lease
                .as_mut()
                .ok_or(ProjectError::Invalid("project lease missing"))?;
            let ids = lease.dataset_ids()?;
            let mut before = Vec::new();
            let mut plans = Vec::new();
            for id in ids {
                let dataset = lease.dataset(&id)?;
                let mut old = std::collections::BTreeMap::new();
                for image in &dataset.index().references {
                    old.insert(
                        (image.image_id.0, MediaKind::Image),
                        image.image.relative.clone(),
                    );
                    if let Some(mask) = &image.mask {
                        old.insert((image.image_id.0, MediaKind::Mask), mask.relative.clone());
                    }
                }
                before.push(MediaDatasetState {
                    id: id.clone(),
                    root: dataset.index().root.clone(),
                    mappings: old,
                });
                let mut renamed = std::collections::BTreeMap::new();
                let mut used = std::collections::BTreeSet::new();
                for image in &dataset.index().references {
                    for (kind, file) in [
                        (MediaKind::Image, Some(&image.image)),
                        (MediaKind::Mask, image.mask.as_ref()),
                    ] {
                        let Some(file) = file else { continue };
                        let Some(candidates) = by_hash.get(&file.sha256) else {
                            return Err(ProjectError::Invalid("media hash mismatch"));
                        };
                        let Some(candidate) = candidates
                            .iter()
                            .find(|candidate| !used.contains(*candidate))
                        else {
                            return Err(ProjectError::Invalid("media hash mismatch"));
                        };
                        let relative = candidate
                            .strip_prefix(&root)
                            .ok()
                            .and_then(|path| path.to_str())
                            .filter(|path| !path.is_empty() && !path.contains(['\\', ':']))
                            .ok_or(ProjectError::Invalid("invalid media path"))?
                            .replace(std::path::MAIN_SEPARATOR, "/");
                        used.insert(candidate.clone());
                        renamed.insert((image.image_id, kind), relative);
                    }
                }
                plans.push((id, renamed));
            }
            let mut count = 0;
            let project = Arc::get_mut(lease).ok_or(ProjectError::Busy)?;
            let mut after = Vec::new();
            for (id, renamed) in &plans {
                count += renamed.len();
                let mappings = renamed
                    .iter()
                    .map(|((image_id, kind), relative)| ((image_id.0, *kind), relative.clone()))
                    .collect();
                after.push(MediaDatasetState {
                    id: id.clone(),
                    root: root.clone(),
                    mappings,
                });
            }
            project.reconnect_datasets(
                plans
                    .into_iter()
                    .map(|(id, renamed)| (id, root.clone(), renamed))
                    .collect(),
            )?;
            mounted.workspace = project.load_scene()?;
            mounted.metadata = project.metadata().clone();
            (count, MediaReconnectCommand { before, after })
        };
        self.media_undo.push(command);
        self.media_redo.clear();
        self.note_history_operation(HistoryKind::Media);
        Ok(count)
    }

    fn apply_media_mapping(&mut self, states: &[MediaDatasetState]) -> Result<(), ProjectError> {
        let mounted = self
            .document
            .mounted
            .as_mut()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        if mounted.reader {
            return Err(ProjectError::Busy);
        }
        let lease = mounted
            .lease
            .as_mut()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let project = Arc::get_mut(lease).ok_or(ProjectError::Busy)?;
        let mut updates = Vec::new();
        for state in states {
            let dataset = project.dataset(&state.id)?;
            let mappings = state
                .mappings
                .iter()
                .map(|((image_id, kind), relative)| -> Result<_, ProjectError> {
                    let image_id = dataset
                        .index()
                        .references
                        .iter()
                        .find(|image| image.image_id.0 == *image_id)
                        .map(|image| image.image_id)
                        .ok_or(ProjectError::Invalid("unknown media reference"))?;
                    Ok(((image_id, *kind), relative.clone()))
                })
                .collect::<Result<std::collections::BTreeMap<_, _>, ProjectError>>()?;
            updates.push((state.id.clone(), state.root.clone(), mappings));
        }
        project.restore_dataset_mappings(updates)?;
        mounted.workspace = project.load_scene()?;
        mounted.metadata = project.metadata().clone();
        Ok(())
    }

    pub(super) fn note_history_operation(&mut self, kind: HistoryKind) {
        self.history_timeline.record(kind);
    }

    pub(super) fn history_kind(&self, undo: bool) -> Option<HistoryKind> {
        self.history_timeline.next(undo)
    }

    pub(super) fn complete_history_step(&mut self, undo: bool, kind: HistoryKind) {
        let _ = self.history_timeline.complete(undo, kind);
    }

    fn reset_history_timeline(&mut self) {
        self.history_timeline.clear();
        if let Some(document) = &self.editor_document {
            self.history_timeline
                .seed_editor(document.document.history().cursor);
        }
    }

    pub(crate) fn media_history_step(&mut self, undo: bool) -> bool {
        if self.scene_read_only() {
            return false;
        }
        let Some(command) = (if undo {
            self.media_undo.pop()
        } else {
            self.media_redo.pop()
        }) else {
            return false;
        };
        let result = self.apply_media_mapping(if undo {
            &command.before
        } else {
            &command.after
        });
        if result.is_ok() {
            if undo {
                self.media_redo.push(command);
            } else {
                self.media_undo.push(command);
            }
            true
        } else {
            self.shell.warning = Some("project.media_reconnect_failed");
            if undo {
                self.media_undo.push(command);
            } else {
                self.media_redo.push(command);
            }
            false
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_missing_media(&self) -> Result<usize, ProjectError> {
        let mounted = self
            .document
            .mounted
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        let lease = mounted
            .lease
            .as_ref()
            .ok_or(ProjectError::Invalid("project lease missing"))?;
        Ok(lease.missing_media()?.len())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_reconnect_media(&mut self, root: PathBuf) -> Result<usize, String> {
        self.reconnect_media_root(&root)
            .map_err(|error| error.to_string())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_brush(&self) -> &BrushViewer {
        &self.brush
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_remove_nodes(&mut self, nodes: &[SceneNodeId]) {
        for &node in nodes {
            let _ = self.viewer.remove(node);
        }
        self.viewer.clear_selected();
        self.scene_bridge = scene_bridge::SceneBridge::new(&self.viewer);
        self.editor_document = None;
        self.evaluated_instances.clear();
        self.targets = Default::default();
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_reset_merge_history(&mut self) {
        self.merge_history = pensieve_application::viewer::MergeHistory::new(&self.viewer);
    }

    fn imports(&mut self, ui: &mut egui::Ui) -> (bool, Option<(String, egui::RichText)>) {
        let language = self.preferences.language;
        self.scene_bridge.set_read_only(self.scene_read_only());
        let progress = self.load.as_ref().map(Load::progress);
        // Drain raw events once, then classify the whole drop before any task
        // is queued. This keeps mixed and unsupported drops observable.
        let dropped: Vec<_> = ui
            .input_mut(|i| std::mem::take(&mut i.raw.dropped_files))
            .into_iter()
            .map(|file| file.path().to_owned())
            .collect();
        if !dropped.is_empty() {
            let preview = self::intent::preview_drop(dropped);
            self.drop_preview = None;
            if preview.intent == self::intent::DropIntent::Unsupported {
                self.notice = Some(preview.message());
            } else {
                if preview.mixed || !preview.unsupported.is_empty() || !preview.ignored.is_empty() {
                    self.notice = Some(preview.message());
                } else {
                    self.notice = None;
                }
                let selected: Vec<&PathBuf> = match preview.route_intent() {
                    self::intent::DropIntent::OpenProject => preview
                        .accepted
                        .iter()
                        .filter(|path| classify_drop(path) == DropTarget::Project)
                        .take(1)
                        .collect(),
                    self::intent::DropIntent::ImportModel => preview
                        .accepted
                        .iter()
                        .filter(|path| {
                            matches!(classify_drop(path), DropTarget::Ply | DropTarget::Sog)
                        })
                        .collect(),
                    self::intent::DropIntent::ConfigureMedia => preview
                        .accepted
                        .iter()
                        .filter(|path| classify_drop(path) == DropTarget::TrainingWorkspace)
                        .take(1)
                        .collect(),
                    self::intent::DropIntent::Mixed | self::intent::DropIntent::Unsupported => {
                        Vec::new()
                    }
                };
                for path in selected {
                    let in_flight = progress.as_ref().is_some_and(|p| p.result.is_none())
                        && self.path.as_ref() == Some(path);
                    if !in_flight && !self.pending.contains(path) {
                        self.pending.push_back(path.clone());
                    }
                }
            }
        }
        let busy = progress.as_ref().is_some_and(|p| p.result.is_none());
        let report = progress.as_ref().map(|p| {
            let stage = match p.stage {
                pensieve_application::loading::Stage::Reading => {
                    pensieve_ui::i18n::text("loading.reading", language).unwrap_or("Reading")
                }
                pensieve_application::loading::Stage::Converting => {
                    pensieve_ui::i18n::text("loading.converting", language).unwrap_or("Converting")
                }
                pensieve_application::loading::Stage::Uploading => {
                    pensieve_ui::i18n::text("loading.uploading", language).unwrap_or("Uploading")
                }
                pensieve_application::loading::Stage::Indexing => {
                    pensieve_ui::i18n::text("loading.indexing", language).unwrap_or("Indexing")
                }
                pensieve_application::loading::Stage::Finalizing => "Finalizing",
                pensieve_application::loading::Stage::Finished => "Finished",
            };
            let detail = format!(
                "{stage}   Read {}/{} bytes   Converted {}/{}   Uploaded {}/{}",
                p.bytes, p.file_bytes, p.converted, p.points, p.uploaded, p.points
            );
            let file = self
                .path
                .as_deref()
                .and_then(|path| path.file_name())
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let status = match &p.result {
                None => Ok(if p.cancelling {
                    pensieve_ui::i18n::text("loading.cancelling", language)
                        .unwrap_or("Cancelling safely…")
                        .into()
                } else {
                    format!(
                        "{} {file}",
                        pensieve_ui::i18n::text("state.loading", language).unwrap_or("Loading…")
                    )
                }),
                Some(Ok(v)) if self.viewer.versions().contains_key(&v.asset) => Ok(format!(
                    "{} {}",
                    pensieve_ui::i18n::text("loading.completed", language)
                        .unwrap_or("Import complete"),
                    v.asset.0
                )),
                Some(Ok(v)) if self.rejected_import == Some(v.asset) => {
                    Err(pensieve_ui::i18n::text("asset.failed", language)
                        .unwrap()
                        .into())
                }
                Some(Ok(v)) => {
                    let reimport = self
                        .loading_reimport
                        .take()
                        .filter(|(id, _)| *id == v.asset);
                    let result = if let Some((_, target)) = reimport {
                        if self.asset_target() != Some(target) {
                            Err(scene_bridge::SceneBridgeError::StaleTarget)
                        } else {
                            self.scene_bridge.reimport(
                                &mut self.viewer,
                                target,
                                *v,
                                self.path.clone().expect("model source"),
                            )
                        }
                    } else {
                        self.scene_bridge
                            .import(&mut self.viewer, *v, file.to_string())
                    };
                    result
                        .map(|()| {
                            if reimport.is_some() {
                                self.clear_stale_point_selections();
                            }
                            self.budget_recovery = None;
                            self.targets.adopt_viewer_selection(&self.viewer);
                            if self.document.source.is_none() && !self.document.untitled {
                                self.document.source = self
                                    .path
                                    .as_deref()
                                    .and_then(|p| std::path::absolute(p).ok());
                            }
                            self.fit_after_load = true;
                            let points =
                                self.viewer.selected_asset().map_or(0, |asset| asset.points);
                            self.toast = Some((
                                pensieve_ui::i18n::format(
                                    "loading.toast",
                                    language,
                                    &[("points", &points.to_string()), ("file", &file)],
                                )
                                .unwrap(),
                                Instant::now() + Duration::from_secs(3),
                            ));
                            format!("Loaded asset {}", v.asset.0)
                        })
                        .map_err(|e| {
                            // A completed Load is polled again on every frame. Reject
                            // exactly once and release its unmounted upload.
                            self.rejected_import = Some(v.asset);
                            let _ = self.viewer.gpu().release_asset(v.asset);
                            let key = Self::asset_error_key(&e);
                            if reimport.is_some() {
                                self.shell.warning = Some(key);
                            }
                            let message = pensieve_ui::i18n::text(key, language)
                                .unwrap_or("Import failed")
                                .to_owned();
                            self.finish_budget_recovery_retry(message.clone());
                            message
                        })
                }
                Some(Err(e)) => {
                    let target = self.loading_reimport.take().map(|(_, target)| target);
                    if let pensieve_application::loading::LoadError::Budget { resource, detail } =
                        &e
                    {
                        self.budget_recovery_failure(
                            *detail,
                            resource,
                            progress
                                .as_ref()
                                .map_or(pensieve_application::loading::Stage::Finished, |p| {
                                    p.stage
                                }),
                            target,
                        );
                    } else {
                        self.finish_budget_recovery_retry(e.to_string());
                    }
                    Err(e.to_string())
                }
            };
            let text = match status {
                Ok(message) => egui::RichText::new(message),
                Err(error) => egui::RichText::new(format!("{file} — {error}"))
                    .color(ui.visuals().error_fg_color),
            };
            (detail, text)
        });
        if let Some(notice) = &self.notice {
            ui.colored_label(ui.visuals().warn_fg_color, notice);
        }
        if let Some((message, until)) = &self.toast
            && Instant::now() < *until
        {
            // Only the scoped workspace has the orientation gizmo. The
            // diagnostic inspector reserves its toolbar for notices.
            let (anchor, offset) = if self.input.is_some() && !self.shell.diagnostic {
                (egui::Align2::CENTER_TOP, egui::vec2(0., 152.))
            } else {
                (egui::Align2::RIGHT_TOP, egui::vec2(-16., 48.))
            };
            egui::Area::new(egui::Id::new("studio-import-toast"))
                .anchor(anchor, offset)
                .order(egui::Order::Foreground)
                .interactable(false)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_max_width((ui.ctx().content_rect().width() - 48.).clamp(80., 450.));
                        ui.add(egui::Label::new(message).truncate());
                    });
                });
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }
        if let Some((name, until)) = &self.shared_toast
            && Instant::now() < *until
        {
            let message =
                pensieve_ui::i18n::format("asset.shared", language, &[("name", name)]).unwrap();
            egui::Area::new(egui::Id::new("studio-instance-toast"))
                .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-16., -40.))
                .order(egui::Order::Foreground)
                .interactable(false)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_max_width((ui.ctx().content_rect().width() - 48.).clamp(80., 450.));
                        ui.label(message);
                    });
                });
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }
        (busy, report)
    }

    fn budget_recovery_action(&mut self, action: BudgetRecoveryAction, ctx: &egui::Context) {
        match action {
            BudgetRecoveryAction::None => {}
            BudgetRecoveryAction::Close => {
                if let Some(recovery) = &mut self.budget_recovery {
                    recovery.visible = false;
                }
            }
            BudgetRecoveryAction::Reclaim => {
                let gpu_before = self.viewer.gpu().ledger().snapshot();
                let host_before = self.viewer.gpu().asset_store().cpu_ledger().snapshot();
                let _ = self.viewer.gpu().collect_reclaimable();
                let gpu_after = self.viewer.gpu().ledger().snapshot();
                let host_after = self.viewer.gpu().asset_store().cpu_ledger().snapshot();
                let released = gpu_before
                    .active
                    .saturating_add(gpu_before.reserved)
                    .saturating_sub(gpu_after.active.saturating_add(gpu_after.reserved))
                    .saturating_add(
                        host_before
                            .active
                            .saturating_add(host_before.reserved)
                            .saturating_sub(host_after.active.saturating_add(host_after.reserved)),
                    );
                let (available, limit) = if self
                    .budget_recovery
                    .as_ref()
                    .is_some_and(|recovery| recovery.resource == "CPU")
                {
                    let limit = self
                        .viewer
                        .gpu()
                        .asset_store()
                        .cpu_ledger()
                        .budget()
                        .bytes();
                    (
                        limit.saturating_sub(host_after.active.saturating_add(host_after.reserved)),
                        limit,
                    )
                } else {
                    let limit = self.viewer.gpu().ledger().budget().bytes();
                    (
                        limit.saturating_sub(gpu_after.active.saturating_add(gpu_after.reserved)),
                        limit,
                    )
                };
                self.telemetry.invalidate();
                if let Some(recovery) = &mut self.budget_recovery {
                    recovery.available = available;
                    recovery.limit = limit;
                    recovery.released_bytes = Some(released);
                    recovery.status = Some(
                        pensieve_ui::i18n::format(
                            "loading.budget_released",
                            self.preferences.language,
                            &[
                                ("bytes", &released.to_string()),
                                ("available", &available.to_string()),
                            ],
                        )
                        .unwrap_or_else(|| {
                            format!("Released {released} B, available {available} B")
                        }),
                    );
                }
                ctx.request_repaint();
            }
            BudgetRecoveryAction::Raise(budget) => {
                self.shell.budget_request = Some(budget);
                let applying = self.tr("loading.budget_applying");
                if let Some(recovery) = &mut self.budget_recovery {
                    recovery.status = Some(applying.into());
                }
                ctx.request_repaint();
            }
            BudgetRecoveryAction::Retry => {
                let retrying =
                    pensieve_ui::i18n::text("loading.budget_retrying", self.preferences.language)
                        .unwrap_or("Retrying with the original replacement target…");
                let Some(recovery) = &mut self.budget_recovery else {
                    return;
                };
                if recovery.photo_training {
                    recovery.visible = false;
                    recovery.retry_locked = false;
                    self.shell.budget_recovery_seen = false;
                    ctx.request_repaint();
                    return;
                }
                if recovery.retry_locked {
                    return;
                }
                recovery.retry_locked = true;
                recovery.status = Some(retrying.into());
                // DLG-07 owns budget failures. Dismiss any stale DLG-08
                // diagnostic before re-queueing the import.
                self.shell.dismiss_jobs_diagnostic();
                let source = recovery.source.clone();
                let target = recovery.target;
                self.load.take();
                self.rejected_import = None;
                if let Some(target) = target {
                    self.queued_reimport = Some((source.clone(), target));
                }
                if !self.pending.iter().any(|path| path == &source) {
                    self.pending.push_front(source);
                }
                ctx.request_repaint();
            }
        }
    }

    fn budget_recovery_card(&mut self, ui: &mut egui::Ui) {
        self.budget_recovery_rect = None;
        let Some(recovery) = &mut self.budget_recovery else {
            return;
        };
        if !recovery.visible {
            return;
        }
        let ctx = ui.ctx().clone();
        let content = ctx.content_rect();
        let width = (content.width() - 32.).clamp(320., 560.);
        let pos = egui::pos2(
            content.center().x - width / 2.,
            (content.center().y - 210.).max(16.),
        );
        let language = self.preferences.language;
        let reclaimable = self.viewer.gpu().reclaimable_bytes();
        let mut action = BudgetRecoveryAction::None;
        let area = egui::Area::new(egui::Id::new("studio.budget-recovery-dlg07"))
            .order(egui::Order::Foreground)
            .fixed_pos(pos)
            .show(&ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .inner_margin(egui::Margin::same(16))
                    .show(ui, |ui| {
                        ui.set_min_width(width - 32.);
                        ui.heading(
                            pensieve_ui::i18n::text("loading.budget_recovery_title", language)
                                .unwrap_or("Budget recovery"),
                        );
                        ui.label(
                            pensieve_ui::i18n::text("loading.budget_recovery_body", language)
                                .unwrap_or(
                                    "The import needs more memory than is currently available.",
                                ),
                        );
                        ui.separator();
                        for (label, value) in [
                            ("loading.budget_requested", recovery.requested),
                            ("loading.budget_available", recovery.available),
                            ("loading.budget_limit", recovery.limit),
                        ] {
                            ui.horizontal(|ui| {
                                ui.label(pensieve_ui::i18n::text(label, language).unwrap_or(label));
                                ui.monospace(format!("{value} B"));
                            });
                        }
                        ui.horizontal(|ui| {
                            ui.label(
                                pensieve_ui::i18n::text("loading.budget_resource", language)
                                    .unwrap_or("Resource"),
                            );
                            ui.monospace(recovery.resource);
                            ui.label(
                                pensieve_ui::i18n::text("loading.budget_stage", language)
                                    .unwrap_or("Stage"),
                            );
                            ui.monospace(format!("{:?}", recovery.stage));
                        });
                        if let Some(status) = &recovery.status {
                            ui.colored_label(pensieve_ui::theme::WARNING, status);
                        }
                        if let Some(bytes) = recovery.released_bytes {
                            ui.monospace(format!(
                                "{} {bytes} B",
                                pensieve_ui::i18n::text("loading.budget_released_bytes", language)
                                    .unwrap_or("Released")
                            ));
                        }
                        ui.separator();
                        let release = ui
                            .add_enabled(
                                reclaimable > 0,
                                egui::Button::new(
                                    pensieve_ui::i18n::text("loading.budget_release", language)
                                        .unwrap_or("Release reclaimable memory"),
                                ),
                            )
                            .on_disabled_hover_text(
                                pensieve_ui::i18n::text(
                                    "loading.budget_release_disabled",
                                    language,
                                )
                                .unwrap_or("No reclaimable memory"),
                            );
                        if release.clicked() {
                            action = BudgetRecoveryAction::Reclaim;
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                pensieve_ui::i18n::text("loading.budget_raise", language)
                                    .unwrap_or("Raise budget"),
                            );
                            for (budget, key) in [
                                (Budget::Lite, "vram.lite"),
                                (Budget::Standard, "vram.std"),
                                (Budget::Pro, "vram.pro"),
                            ] {
                                let current = self.viewer.gpu().ledger().budget() == budget;
                                let button = ui
                                    .add_enabled(
                                        !current,
                                        egui::Button::new(
                                            pensieve_ui::i18n::text(key, language)
                                                .unwrap_or("Budget"),
                                        ),
                                    )
                                    .on_disabled_hover_text(
                                        pensieve_ui::i18n::text(
                                            "top.vram_budget_current",
                                            language,
                                        )
                                        .unwrap_or("Current budget"),
                                    );
                                if button.clicked() {
                                    action = BudgetRecoveryAction::Raise(budget);
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                pensieve_ui::i18n::text("top.vram_custom_bytes", language)
                                    .unwrap_or("Custom (bytes)"),
                            );
                            ui.text_edit_singleline(&mut recovery.custom_budget);
                            if ui
                                .button(
                                    pensieve_ui::i18n::text("vram.custom", language)
                                        .unwrap_or("Custom"),
                                )
                                .clicked()
                            {
                                if let Ok(bytes) = recovery.custom_budget.trim().parse::<u64>() {
                                    if bytes == 0 {
                                        recovery.custom_budget =
                                            self.viewer.gpu().ledger().budget().bytes().to_string();
                                        recovery.status = Some(
                                            pensieve_ui::i18n::text(
                                                "top.vram_budget_invalid",
                                                language,
                                            )
                                            .unwrap_or("Budget must be a positive integer in bytes")
                                            .into(),
                                        );
                                    } else if let Ok(budget) = Budget::Custom(bytes).validate() {
                                        action = BudgetRecoveryAction::Raise(budget);
                                    } else {
                                        recovery.custom_budget =
                                            self.viewer.gpu().ledger().budget().bytes().to_string();
                                        recovery.status = Some(
                                            pensieve_ui::i18n::text(
                                                "top.vram_budget_startup",
                                                language,
                                            )
                                            .unwrap_or("Budget is below fixed startup overhead")
                                            .into(),
                                        );
                                    }
                                } else {
                                    recovery.custom_budget =
                                        self.viewer.gpu().ledger().budget().bytes().to_string();
                                    recovery.status = Some(
                                        pensieve_ui::i18n::text(
                                            "top.vram_budget_invalid",
                                            language,
                                        )
                                        .unwrap_or("Budget must be a positive integer in bytes")
                                        .into(),
                                    );
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            let retry = ui
                                .add_enabled(
                                    !recovery.retry_locked,
                                    egui::Button::new(
                                        pensieve_ui::i18n::text("loading.budget_retry", language)
                                            .unwrap_or("Retry import"),
                                    ),
                                )
                                .on_disabled_hover_text(
                                    pensieve_ui::i18n::text(
                                        "loading.budget_retry_disabled",
                                        language,
                                    )
                                    .unwrap_or("Retry is already in progress"),
                                );
                            if retry.clicked() {
                                action = BudgetRecoveryAction::Retry;
                            }
                            if ui
                                .button(
                                    pensieve_ui::i18n::text("action.close", language)
                                        .unwrap_or("Close"),
                                )
                                .clicked()
                            {
                                action = BudgetRecoveryAction::Close;
                            }
                        });
                    });
            });
        self.budget_recovery_rect = Some(area.response.rect);
        self.budget_recovery_action(action, &ctx);
    }

    fn import_ui(&mut self, ui: &mut egui::Ui) {
        let (busy, report) = self.imports(ui);
        if let Some((detail, text)) = report {
            ui.add(egui::Label::new(detail).truncate());
            ui.add(egui::Label::new(text).truncate());
        }
        // Keep the same single text row above the physical-pixel viewport.
        ui.allocate_ui_with_layout(
            egui::vec2(
                ui.available_width(),
                ui.text_style_height(&egui::TextStyle::Body),
            ),
            egui::Layout::left_to_right(egui::Align::Min),
            |ui| {
                if self.viewer.project().is_some() {
                    let assets_label = self.tr("dock.assets");
                    ui.toggle_value(&mut self.assets_open, assets_label);
                }
                if ui
                    .add_enabled(!busy, egui::Link::new(self.tr("menu.project")))
                    .on_disabled_hover_text(self.tr("menu.busy"))
                    .clicked()
                {
                    self.project = Some(Default::default());
                    ui.ctx().request_repaint();
                }
                if ui
                    .add_enabled(!busy, egui::Link::new(self.tr("menu.actions")))
                    .on_disabled_hover_text(self.tr("menu.busy"))
                    .clicked()
                {
                    self.actions = Some(Default::default());
                    ui.ctx().request_repaint();
                }
                if ui.available_width() > 760. {
                    ui.label(self.tr("welcome.drop_formats_hint"));
                }
                if ui
                    .add_enabled(!busy, egui::Link::new(self.tr("menu.photos")))
                    .on_disabled_hover_text(self.tr("menu.busy"))
                    .clicked()
                {
                    self.open_work_panel(WorkPanel::Photos);
                    ui.ctx().request_repaint();
                }
                if ui
                    .add_enabled(!busy, egui::Link::new(self.tr("menu.inspect")))
                    .on_disabled_hover_text(self.tr("menu.busy"))
                    .clicked()
                {
                    self.open_work_panel(WorkPanel::Inspection);
                }
                if ui
                    .add_enabled(!busy, egui::Link::new(self.tr("dock.edit_run")))
                    .on_disabled_hover_text(self.tr("menu.busy"))
                    .clicked()
                {
                    self.open_editor();
                    ui.ctx().request_repaint();
                }
                if Self::synthetic_training_available()
                    && ui
                        .add_enabled(!busy, egui::Link::new(self.tr("menu.training")))
                        .on_disabled_hover_text(self.tr("menu.busy"))
                        .clicked()
                {
                    self.open_work_panel(WorkPanel::Training);
                    ui.ctx().request_repaint();
                }
            },
        );
        if photos::summary(ui, self) {
            self.result = None;
        }
        if self.active_work_panel() {
            return;
        }
        if busy {
            let cancel = ui.button("Cancel (Esc)");
            if let Some(dispatch) = &mut self.input {
                dispatch.load_focused = cancel.has_focus();
            }
            if cancel.clicked()
                || (self.input.is_none() && ui.input(|i| i.key_pressed(egui::Key::Escape)))
            {
                self.load.as_ref().unwrap().cancel();
            }
            ui.ctx().request_repaint_after(Duration::from_millis(16));
            return;
        }
        let dropped = self.pending.pop_front();
        let reopen = self.path.is_some()
            && (ui
                .button(if self.input.is_some() {
                    "Reopen"
                } else {
                    "Reopen (R)"
                })
                .clicked()
                || (self.input.is_none()
                    && !ui.ctx().egui_wants_keyboard_input()
                    && ui.input(|i| i.key_pressed(egui::Key::R))));
        if let Some(path) = dropped.or_else(|| self.path.clone().filter(|_| reopen)) {
            self.open_path(ui, path);
        }
    }

    fn open_path(&mut self, ui: &mut egui::Ui, path: PathBuf) {
        let reimport = self
            .queued_reimport
            .take()
            .filter(|(source, _)| *source == path);
        if matches!(classify_drop(&path), DropTarget::Ply | DropTarget::Sog)
            && (self.scene_read_only()
                || self.document.mounted.as_ref().is_some_and(|m| m.external))
        {
            self.shell.warning = Some(if self.scene_read_only() {
                "project.readonly_hint"
            } else {
                "project.loaded"
            });
            return;
        }
        match classify_drop(&path) {
            DropTarget::Project => {
                let project_path = if path
                    .file_name()
                    .is_some_and(|name| name.eq_ignore_ascii_case("project.json"))
                {
                    path.parent().unwrap_or(path.as_path()).to_owned()
                } else {
                    path.clone()
                };
                if self.input.is_some() && !self.shell.diagnostic {
                    self.open_document(project_path, ui.ctx());
                } else {
                    self.project = Some(pensieve_ui::project::Desktop::startup(&project_path));
                }
                self.error = None;
                ui.ctx().request_repaint();
            }
            DropTarget::TrainingWorkspace => {
                self.notice = Some(self.tr("picker.media_pending").into());
                ui.ctx().request_repaint();
            }
            DropTarget::Unsupported => {
                self.notice = Some(unsupported_drop_message(&path));
                ui.ctx().request_repaint();
            }
            DropTarget::Sog => {
                self.path = Some(path.clone());
                let load =
                    Load::start_sog(self.assets.clone(), AssetId(self.next), path, self.interval);
                match load {
                    Ok(load) => {
                        let retrying = self.tr("loading.budget_retrying");
                        if self
                            .budget_recovery
                            .as_ref()
                            .is_none_or(|recovery| !recovery.retry_locked)
                        {
                            self.budget_recovery = None;
                        } else if let Some(recovery) = &mut self.budget_recovery {
                            recovery.status = Some(retrying.into());
                        }
                        self.shell.budget_recovery_seen = false;
                        self.loading_reimport =
                            reimport.map(|(_, target)| (AssetId(self.next), target));
                        self.next += 1;
                        self.load = Some(load);
                        self.error = None;
                    }
                    Err(e) => {
                        self.load = None;
                        self.error = Some(e.to_string());
                    }
                }
                ui.ctx().request_repaint();
            }
            DropTarget::Ply => {
                self.path = Some(path.clone());
                let load = Load::start(
                    self.assets.clone(),
                    AssetId(self.next),
                    path,
                    BrushPly,
                    self.interval,
                );
                match load {
                    Ok(load) => {
                        let retrying = self.tr("loading.budget_retrying");
                        if self
                            .budget_recovery
                            .as_ref()
                            .is_none_or(|recovery| !recovery.retry_locked)
                        {
                            self.budget_recovery = None;
                        } else if let Some(recovery) = &mut self.budget_recovery {
                            recovery.status = Some(retrying.into());
                        }
                        self.shell.budget_recovery_seen = false;
                        self.loading_reimport =
                            reimport.map(|(_, target)| (AssetId(self.next), target));
                        self.next += 1;
                        self.load = Some(load);
                        self.error = None;
                    }
                    Err(e) => {
                        self.load = None;
                        self.error = Some(e.to_string());
                    }
                }
                ui.ctx().request_repaint();
            }
        }
    }

    pub(crate) fn completed(&self) -> usize {
        self.completed.load(Ordering::Acquire)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn set_sog_export_path(&mut self, path: String) {
        self.save_sog_as = path;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn set_ply_export_path(&mut self, path: String) {
        self.save_as = path;
    }
}

// Only launch() constructs this outer layer, inside the eframe app creator.
// Neither Studio nor a test wrapper can obtain or replay the startup job.
pub(crate) struct Native<A> {
    owner: Handles,
    renderer: Renderer,
    pub(crate) app: A,
    startup: Vec<egui::DroppedFileHandle>,
    #[cfg(target_os = "macos")]
    presses: macos::Presses,
}

impl<A> Native<A> {
    pub(crate) fn new(owner: Handles, renderer: Renderer, app: A) -> Self {
        Self {
            owner,
            renderer,
            app,
            startup: Vec::new(),
            #[cfg(target_os = "macos")]
            presses: Default::default(),
        }
    }
    fn ready(&self) -> bool {
        self.renderer
            .read()
            .callback_resources
            .contains::<PainterSlots>()
    }
}

impl<A: eframe::App> eframe::App for Native<A> {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        #[cfg(target_os = "macos")]
        self.presses.restore_in(ctx, input);
        self.app.raw_input_hook(ctx, input);
        if !self.ready() || !self.startup.is_empty() {
            for file in input.dropped_files.drain(..) {
                if !self.startup.iter().any(|f| f.path() == file.path()) {
                    self.startup.push(file);
                }
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let current = frame.wgpu_render_state().expect("wgpu frame");
        assert!(
            Arc::ptr_eq(&self.renderer, &current.renderer),
            "eframe renderer changed"
        );
        // The private winit Painter holds a separate, non-exported clone of
        // RenderState. Bind its field locations before emitting any jobs that
        // depend on them. No borrowed GPU objects are imported by this step.
        if !self.ready() {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                ui.max_rect(),
                PinPainter(self.owner.clone()),
            ));
            ui.ctx().request_repaint();
            return;
        }
        // Check readiness here as well: prepare may run between the input
        // hook and ui, or the previous paint job may have been discarded.
        ui.input_mut(|i| i.raw.dropped_files.append(&mut self.startup));
        self.app.ui(ui, frame);
    }
}

impl Studio {
    fn drop_blocked(&self) -> bool {
        drop_blocked_state([
            self.dialog_active,
            self.shell.covered(),
            self.actions.is_some(),
            self.editor.is_some(),
            self.project.is_some(),
            self.active_work_panel(),
            false,
            false,
        ])
    }

    fn begin_welcome_dialog(
        &mut self,
        card: Option<pensieve_ui::WelcomeCard>,
        frame: &eframe::Frame,
        ctx: &egui::Context,
    ) {
        use pensieve_studio::dialogs::{Native, Operation};
        let operation = match card {
            Some(pensieve_ui::WelcomeCard::Media) => Operation::PickFolder,
            Some(pensieve_ui::WelcomeCard::MediaVideo) => Operation::PickFile,
            Some(pensieve_ui::WelcomeCard::Model)
            | Some(pensieve_ui::WelcomeCard::Project)
            | None => Operation::PickFile,
        };
        let filter = match card {
            Some(pensieve_ui::WelcomeCard::Model) => {
                Some((self.tr("picker.model"), &["ply", "sog"][..]))
            }
            Some(pensieve_ui::WelcomeCard::Project) => {
                Some((self.tr("picker.project"), &["pensieve", "json"][..]))
            }
            Some(pensieve_ui::WelcomeCard::Media) => None,
            None => Some((
                self.tr("scene.import_filter"),
                pensieve_studio::dialogs::IMPORT_EXTENSIONS,
            )),
            Some(pensieve_ui::WelcomeCard::MediaVideo) => Some((
                self.tr("picker.video"),
                &["mp4", "mov", "m4v", "mkv", "webm", "avi"][..],
            )),
        };
        let mut port = Native {
            frame,
            context: ctx,
            filter,
        };
        self.dialog_active = true;
        self.dialog_card = card;
        #[allow(unused_mut)]
        let mut port: &mut dyn pensieve_studio::dialogs::DialogPort = &mut port;
        #[cfg(test)]
        let mut mock;
        #[cfg(test)]
        if let Some((outcome, seen)) = self.test_picker.as_mut() {
            struct Picker(pensieve_studio::dialogs::Outcome);
            impl pensieve_studio::dialogs::DialogPort for Picker {
                fn start(
                    &mut self,
                    operation: Operation,
                    completion: pensieve_studio::dialogs::Completion,
                ) {
                    assert_eq!(operation, Operation::PickFile);
                    completion.deliver(self.0.clone());
                }
            }
            *seen = filter
                .unwrap()
                .1
                .iter()
                .map(|ext| ext.to_string())
                .collect();
            mock = Picker(outcome.clone());
            port = &mut mock;
        }
        let request = match operation {
            Operation::PickFile => self.dialogs.pick_file(port),
            Operation::PickFolder => self.dialogs.pick_folder(port),
            Operation::SaveFile => None,
        };
        if request.is_none() {
            self.reimport_picker = None;
            self.dialog_active = false;
            self.dialog_card = None;
        }
    }

    pub(crate) fn begin_project_picker(
        &mut self,
        open: bool,
        frame: &eframe::Frame,
        ctx: &egui::Context,
    ) {
        use pensieve_studio::dialogs::{Native, SaveAs};
        let filter = Some((self.tr("picker.project"), &["pensieve", "json"][..]));
        let mut native = Native {
            frame,
            context: ctx,
            filter,
        };
        self.project_picker = Some(open);
        self.dialog_active = true;
        #[allow(unused_mut)]
        let mut port: &mut dyn pensieve_studio::dialogs::DialogPort = if open {
            &mut native
        } else {
            // Keep the native async boundary in one place for Save As too.
            let mut save = SaveAs {
                native,
                file_name: "project.pensieve",
            };
            #[cfg(test)]
            if let Some((outcome, seen)) = self.test_picker.as_mut() {
                struct Picker(pensieve_studio::dialogs::Outcome);
                impl pensieve_studio::dialogs::DialogPort for Picker {
                    fn start(
                        &mut self,
                        _: pensieve_studio::dialogs::Operation,
                        completion: pensieve_studio::dialogs::Completion,
                    ) {
                        completion.deliver(self.0.clone());
                    }
                }
                seen.clear();
                seen.push("pensieve".into());
                let mut mock = Picker(outcome.clone());
                self.dialogs.save_file(&mut mock);
                return;
            }
            let request = self.dialogs.save_file(&mut save);
            if request.is_none() {
                self.project_picker = None;
                self.dialog_active = false;
            }
            return;
        };
        #[cfg(test)]
        if let Some((outcome, seen)) = self.test_picker.as_mut() {
            struct Picker(pensieve_studio::dialogs::Outcome);
            impl pensieve_studio::dialogs::DialogPort for Picker {
                fn start(
                    &mut self,
                    _: pensieve_studio::dialogs::Operation,
                    completion: pensieve_studio::dialogs::Completion,
                ) {
                    completion.deliver(self.0.clone());
                }
            }
            seen.clear();
            seen.extend(["pensieve".into(), "json".into()]);
            let mut mock = Picker(outcome.clone());
            self.dialogs.pick_file(&mut mock);
            return;
        }
        if self.dialogs.pick_file(port).is_none() {
            self.project_picker = None;
            self.dialog_active = false;
        }
    }

    fn poll_welcome_dialog(&mut self, ctx: &egui::Context) {
        if self.media_picker {
            let Some((_, outcome)) = self.dialogs.take() else {
                return;
            };
            self.media_request = None;
            self.media_picker = false;
            self.dialog_active = false;
            match outcome {
                pensieve_studio::dialogs::Outcome::Selected(path) => {
                    match self.reconnect_media_root(&path) {
                        Ok(_) => {
                            self.media_prompt = None;
                            self.shell.warning = None;
                        }
                        Err(_) => self.shell.warning = Some("project.media_reconnect_failed"),
                    }
                }
                pensieve_studio::dialogs::Outcome::Cancelled
                | pensieve_studio::dialogs::Outcome::CancelledOrUnavailable => {
                    self.shell.warning = None;
                }
                pensieve_studio::dialogs::Outcome::BackendUnavailable => {
                    self.shell.warning = Some("picker.unavailable");
                }
                pensieve_studio::dialogs::Outcome::PermissionDenied => {
                    self.shell.warning = Some("picker.denied");
                }
            }
            ctx.request_repaint();
            return;
        }
        if let Some(open) = self.project_picker {
            let Some((_, outcome)) = self.dialogs.take() else {
                return;
            };
            self.project_picker = None;
            self.dialog_active = false;
            match outcome {
                pensieve_studio::dialogs::Outcome::Selected(path) => {
                    if open {
                        let project_path = if path
                            .file_name()
                            .is_some_and(|name| name.eq_ignore_ascii_case("project.json"))
                        {
                            path.parent().unwrap_or(&path).to_owned()
                        } else {
                            path
                        };
                        self.open_document(project_path, ctx);
                    } else if let Ok(path) = std::path::absolute(path) {
                        if path.exists() {
                            self.save_as_confirmation = Some(path);
                        } else {
                            self.begin_save(Some(path), false, SaveSource::Manual);
                        }
                    } else {
                        self.document.failure = Some("project.save_failed");
                    }
                    ctx.request_repaint();
                }
                pensieve_studio::dialogs::Outcome::Cancelled
                | pensieve_studio::dialogs::Outcome::CancelledOrUnavailable => {}
                pensieve_studio::dialogs::Outcome::BackendUnavailable => {
                    self.notice = Some(self.tr("picker.unavailable").into());
                    ctx.request_repaint();
                }
                pensieve_studio::dialogs::Outcome::PermissionDenied => {
                    self.notice = Some(self.tr("picker.denied").into());
                    ctx.request_repaint();
                }
            }
            return;
        }
        if let Some((_, outcome)) = self.dialogs.take() {
            self.dialog_active = false;
            let card = self.dialog_card.take();
            let reimport = self.reimport_picker.take();
            match outcome {
                pensieve_studio::dialogs::Outcome::Selected(path) => {
                    let photo = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| {
                            matches!(
                                ext.to_ascii_lowercase().as_str(),
                                "jpg" | "jpeg" | "png" | "webp" | "tif" | "tiff" | "heic"
                            )
                        });
                    if card.is_none()
                        && (photo || classify_drop(&path) == DropTarget::TrainingWorkspace)
                    {
                        let input = if photo {
                            path.parent().unwrap_or(&path)
                        } else {
                            &path
                        };
                        self.open_work_panel(WorkPanel::Photos);
                        self.photos.get_or_insert_default().drop_path(input);
                        ctx.request_repaint();
                        return;
                    }
                    let valid = match card {
                        Some(pensieve_ui::WelcomeCard::Model) => {
                            matches!(classify_drop(&path), DropTarget::Ply | DropTarget::Sog)
                        }
                        Some(pensieve_ui::WelcomeCard::Project) => {
                            classify_drop(&path) == DropTarget::Project
                        }
                        Some(pensieve_ui::WelcomeCard::Media) => {
                            classify_drop(&path) == DropTarget::TrainingWorkspace && path.is_dir()
                        }
                        Some(pensieve_ui::WelcomeCard::MediaVideo) => {
                            classify_drop(&path) == DropTarget::TrainingWorkspace
                                && pensieve_application::pipeline::is_video_path(&path)
                        }
                        None => classify_drop(&path) != DropTarget::Unsupported,
                    };
                    if !valid {
                        self.recent_relocation = None;
                        self.notice = Some(match card {
                            Some(pensieve_ui::WelcomeCard::Model) => {
                                self.tr("picker.model_error").into()
                            }
                            Some(pensieve_ui::WelcomeCard::Project) => {
                                self.tr("picker.project_error").into()
                            }
                            Some(pensieve_ui::WelcomeCard::Media)
                            | Some(pensieve_ui::WelcomeCard::MediaVideo) => {
                                self.tr("picker.media_error").into()
                            }
                            None => unsupported_drop_message(&path),
                        });
                    } else if card == Some(pensieve_ui::WelcomeCard::Media)
                        || card == Some(pensieve_ui::WelcomeCard::MediaVideo)
                    {
                        self.notice = Some(self.tr("picker.media_pending").into());
                    } else {
                        self.notice = None;
                        if self.recent_relocation.is_some()
                            && card == Some(pensieve_ui::WelcomeCard::Project)
                        {
                            let project_path = if path
                                .file_name()
                                .is_some_and(|name| name.eq_ignore_ascii_case("project.json"))
                            {
                                path.parent().unwrap_or(&path).to_owned()
                            } else {
                                path.clone()
                            };
                            if let Ok(project_path) = std::path::absolute(project_path) {
                                self.open_document(project_path, ctx);
                                ctx.request_repaint();
                                return;
                            } else {
                                self.recent_relocation = None;
                            }
                        }
                        if matches!(classify_drop(&path), DropTarget::Ply | DropTarget::Sog) && {
                            let ledger = self.viewer.gpu().ledger();
                            let budget = ledger.budget().bytes();
                            let current = ledger.snapshot();
                            budget != 0
                                && u128::from(current.active.saturating_add(current.reserved)) * 100
                                    > u128::from(budget) * 95
                        } {
                            self.shell.warning = Some("scene.vram_warning");
                        }
                        if let Some(target) = reimport {
                            self.queued_reimport = Some((path.clone(), target));
                            self.pending.push_front(path);
                        } else {
                            self.pending.push_back(path);
                        }
                    }
                    ctx.request_repaint();
                }
                pensieve_studio::dialogs::Outcome::Cancelled
                | pensieve_studio::dialogs::Outcome::CancelledOrUnavailable => {
                    self.recent_relocation = None;
                }
                pensieve_studio::dialogs::Outcome::BackendUnavailable => {
                    self.recent_relocation = None;
                    self.notice = Some(self.tr("picker.unavailable").into());
                    ctx.request_repaint();
                }
                pensieve_studio::dialogs::Outcome::PermissionDenied => {
                    self.recent_relocation = None;
                    self.notice = Some(self.tr("picker.denied").into());
                    ctx.request_repaint();
                }
            }
        }
    }
}

impl Studio {
    pub(crate) fn apply_budget_request(&mut self, ctx: &egui::Context) {
        let Some(budget) = self.shell.budget_request.take() else {
            return;
        };
        let budget_started = self.tr("top.vram_budget_started");
        let budget_in_use = self.tr("top.vram_budget_in_use");
        let budget_failed = self.tr("top.vram_budget_failed");
        match self.viewer.gpu().change_budget(budget) {
            Ok(()) => {
                self.telemetry.invalidate();
                let effective = self.viewer.gpu().ledger().budget();
                self.preferences.budget = effective;
                self.shell.vram.restore_budget_input(effective);
                if let Some(recovery) = &mut self.budget_recovery {
                    let snapshot = self.viewer.gpu().ledger().snapshot();
                    let available = snapshot.active.saturating_add(snapshot.reserved);
                    recovery.available = effective.bytes().saturating_sub(available);
                    recovery.limit = effective.bytes();
                    recovery.status = Some(budget_started.into());
                }
                self.shell.warning = Some("top.vram_budget_started");
                if let Some(path) = &self.preference_file
                    && self.preferences.save(path).is_err()
                {
                    self.shell.warning = Some("error.preference_write");
                }
                ctx.request_repaint();
            }
            Err(pensieve_gpu::BudgetError::InUse { .. }) => {
                self.shell
                    .vram
                    .restore_budget_input(self.viewer.gpu().ledger().budget());
                self.shell.warning = Some("top.vram_budget_in_use");
                if let Some(recovery) = &mut self.budget_recovery {
                    recovery.status = Some(budget_in_use.into());
                }
                ctx.request_repaint();
            }
            Err(_) => {
                self.shell
                    .vram
                    .restore_budget_input(self.viewer.gpu().ledger().budget());
                self.shell.warning = Some("top.vram_budget_failed");
                if let Some(recovery) = &mut self.budget_recovery {
                    recovery.status = Some(budget_failed.into());
                }
                ctx.request_repaint();
            }
        }
    }
}

impl eframe::App for Studio {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        if self.exit_guard.pending().is_some() || self.leaving.is_some() {
            self.controls.cancel();
            if let Some(dispatch) = &mut self.input {
                dispatch.suspend();
            }
            if input.viewport().close_requested() && !self.close_approved {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
            return;
        }
        if input.viewport().close_requested() {
            if self.close_approved {
                self.close_approved = false;
            } else {
                self.request_exit(ExitIntent::CloseWindow, ctx);
            }
        }
        self.pending_pointer_events = input
            .events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    egui::Event::PointerMoved(_)
                        | egui::Event::PointerGone
                        | egui::Event::PointerButton { .. }
                )
            })
            .cloned()
            .collect();
        let key_l_allowed = self.shell.is_edit_mode()
            && !ctx.text_edit_focused()
            && self.shell.rename.is_none()
            && self.export.is_none()
            && self.overwrite.is_none()
            && !self.shell.covered()
            && self.shell.popup_rect(ctx).is_none()
            && !egui::Popup::is_any_open(ctx)
            && !ctx.memory(|memory| memory.top_modal_layer().is_some())
            && self
                .input
                .as_ref()
                .is_none_or(|dispatch| dispatch.layers.is_empty() && dispatch.capture.is_none())
            && self.viewport_drag.is_none();
        if key_l_allowed
            && input.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::L,
                        pressed: true,
                        repeat: false,
                        modifiers,
                        ..
                    } if !modifiers.ctrl && !modifiers.command && !modifiers.alt
                )
            })
        {
            self.gizmo_space = match self.gizmo_space {
                pensieve_viewport::gizmo::GizmoSpace::World => {
                    pensieve_viewport::gizmo::GizmoSpace::Local
                }
                pensieve_viewport::gizmo::GizmoSpace::Local => {
                    pensieve_viewport::gizmo::GizmoSpace::World
                }
            };
        }
        if self.export.is_some() || self.overwrite.is_some() {
            // Preserve the dispatcher's key-up and IME bookkeeping while the
            // modal owns input. Never let underlying HUD/dock hit tests steal
            // a text edit, dismissal click or drag.
            input.hovered_files.clear();
            input.dropped_files.clear();
            self.drop_preview = None;
            if let Some(dispatch) = &mut self.input {
                dispatch.suspend();
                dispatch.raw_input_hook(ctx, input);
            }
            return;
        }
        // The floating import card is rendered in the foreground, but it must
        // not become a viewport navigation owner. Keep its previous-frame
        // pointer events away from the dispatcher and restore them for egui.
        let top = self.shell.popup_rect(ctx);
        let popup_events = take_popup_events(ctx, input, &mut self.shell.popup_buttons, top);
        let allow_hud = !self.shell.covered()
            && !egui::Popup::is_any_open(ctx)
            && !ctx.memory(|m| m.top_modal_layer().is_some())
            && self
                .input
                .as_ref()
                .is_none_or(|d| d.layers.is_empty() && d.capture.is_none());
        if allow_hud {
            input.events.retain(|event| !self.hud.overlay_event(event));
            self.update_overlays(self.hud.overlays);
        }
        let floating_events = take_floating_events(input, self.loading_card);
        let scene_events = take_floating_events(input, self.shell.scene_rect);
        let recovery_events = take_floating_events(input, self.budget_recovery_rect);
        let viewport_interacted = self.viewport_rect.is_some_and(|rect| {
            input.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::PointerButton {
                        pos,
                        pressed: true,
                        ..
                    } if rect.contains(*pos)
                )
            })
        });
        self.guard_docks(ctx, input);
        let vram_events = take_floating_events(input, self.shell.vram.popup_rect);
        let hud_events = if allow_hud {
            take_hud_events(input, &self.hud)
        } else {
            vec![]
        };
        self.hud
            .capture(&hud_events, input.time.unwrap_or_default());
        if !input.focused
            || input.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::WindowFocused(false) | egui::Event::PointerGone
                )
            })
        {
            self.hud.clear();
        }
        let escape = input.events.iter().any(|event| {
            matches!(
                event,
                egui::Event::Key {
                    key: egui::Key::Escape,
                    pressed: true,
                    ..
                }
            )
        });
        let gizmo_preview_active = self.input.as_ref().is_some_and(|dispatch| {
            dispatch.capture == Some(pensieve_studio::input::Capture::Gizmo)
        });
        let modifier_preview_active = self.modifier_preview.is_some();
        let viewport_drag_active = self.viewport_drag.is_some();
        if escape && viewport_drag_active {
            self.cancel_viewport_drag();
            input.events.retain(|event| {
                !matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Escape,
                        ..
                    }
                )
            });
        } else if escape && modifier_preview_active {
            self.cancel_modifier_preview();
            input.events.retain(|event| {
                !matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Escape,
                        ..
                    }
                )
            });
        } else if escape && self.editor.is_some() && !gizmo_preview_active {
            self.editor_escape = true;
            input.events.retain(|event| {
                !matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Escape,
                        ..
                    }
                )
            });
        }
        // Inline rename owns Escape at the L1 shell boundary. Clear the draft
        // before global command arbitration sees the key so the original row
        // name is restored without dispatching viewport or scene commands.
        if escape && (self.shell.rename.is_some() || pensieve_ui::scene::cancel_drag(ctx)) {
            self.shell.cancel_rename();
            input.events.retain(|event| {
                !matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Escape,
                        ..
                    }
                )
            });
        }
        let drop_active = self.drop_preview.is_some()
            || !input.hovered_files.is_empty()
            || !input.dropped_files.is_empty();
        if escape || self.drop_blocked() || top.is_some() || self.document.saving.is_some() {
            input.hovered_files.clear();
            input.dropped_files.clear();
            self.drop_preview = None;
            if drop_active && escape {
                input.events.retain(|event| {
                    !matches!(
                        event,
                        egui::Event::Key {
                            key: egui::Key::Escape,
                            ..
                        }
                    )
                });
            }
        } else if !input.hovered_files.is_empty() {
            let paths = input
                .hovered_files
                .iter()
                .filter_map(|file| file.path.clone())
                .collect::<Vec<_>>();
            self.drop_preview = preview_hover(paths);
        } else {
            self.drop_preview = None;
        }
        if self.fit_after_load {
            if let Some(dispatch) = &mut self.input {
                dispatch.fit();
            }
            self.fit_after_load = false;
        }
        let document = self.has_document();
        let populated = self.populated();
        let base_read_only = self.base_scene_read_only();
        let fit_bounds = self.focus_bounds(None);
        let work_panel_active = self.active_work_panel();
        let gizmo_ready = self.shell.is_edit_mode()
            && !self.scene_read_only()
            && (self.has_transform_modifier() || self.has_crop_modifier());
        let capture_gizmo = gizmo_ready
            && input.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        ..
                    } if self.viewport_rect.is_some_and(|rect| rect.contains(*pos))
                        && self.pointer_hit(*pos).is_some()
                )
            });
        if let Some(dispatch) = &mut self.input {
            let covered = self.actions.is_some() || self.project.is_some() || work_panel_active;
            let covered = covered
                || self
                    .budget_recovery
                    .as_ref()
                    .is_some_and(|recovery| recovery.visible);
            if covered {
                dispatch.suspend();
            } else {
                if viewport_interacted {
                    dispatch.context.focus = pensieve_ui::commands::Focus::Viewport;
                }
                dispatch.sync_scene(
                    &self.viewer,
                    self.selecting,
                    self.load
                        .as_ref()
                        .is_some_and(|l| l.progress().result.is_none()),
                );
                dispatch.context.project = document;
                dispatch.context.assets = populated;
                if dispatch.context.read_only != self.last_dispatched_read_only {
                    self.read_only_override = dispatch.context.read_only;
                }
                let read_only = base_read_only || self.read_only_override;
                dispatch.context.read_only = read_only;
                self.last_dispatched_read_only = read_only;
                dispatch.context.busy |= self.document.saving.is_some();
                dispatch.context.selected_nodes = self.targets.selected().len();
                let search_id = egui::Id::new("studio.filter");
                let search_focused = ctx.memory(|memory| memory.focused() == Some(search_id));
                let rename_active = self.shell.rename.is_some();
                if rename_active {
                    dispatch.text = Some(pensieve_studio::input::Text::Rename);
                } else if search_focused {
                    dispatch.text = Some(pensieve_studio::input::Text::Search {
                        nonempty: self.shell.search_nonempty(),
                    });
                } else if matches!(
                    dispatch.text,
                    Some(
                        pensieve_studio::input::Text::Search { .. }
                            | pensieve_studio::input::Text::Rename
                    )
                ) {
                    dispatch.text = None;
                }
                dispatch.set_projection_locked(self.shell.playing());
                let layer = egui::Id::new("studio.overlays");
                if self.hud.open() && allow_hud {
                    dispatch.open(pensieve_studio::input::Layer {
                        id: layer,
                        kind: pensieve_studio::input::LayerKind::Hud,
                        rect: egui::Rect::EVERYTHING,
                        child: None,
                    });
                }
                if capture_gizmo {
                    dispatch.begin_gizmo_capture();
                }
                dispatch.raw_input_hook(ctx, input);
                dispatch.layers.retain(|l| l.id != layer);
                let camera_commands = dispatch.take_camera_commands();
                for (command, from, target) in camera_commands {
                    match command {
                        pensieve_ui::commands::Command::Fit => {
                            let target = fit_bounds
                                .0
                                .map(|target_bounds| {
                                    from.focused_arrays(Some(target_bounds), fit_bounds.1)
                                })
                                .unwrap_or(from);
                            dispatch.set_camera_from(from, target);
                        }
                        pensieve_ui::commands::Command::Home => {
                            dispatch.set_camera_from(from, target)
                        }
                        _ => {}
                    }
                }
                if dispatch.cancel_load()
                    && let Some(load) = &self.load
                {
                    load.cancel();
                }
                // Disabled egui Responses need hover positions, never the button edges.
                if self.shell.playing() {
                    input.events.extend(
                        hud_events
                            .into_iter()
                            .filter(|event| matches!(event, egui::Event::PointerMoved(_))),
                    );
                }
                if !rename_active {
                    self.dispatch_shell();
                }
                restore_floating_events(input, vram_events);
                restore_floating_events(input, recovery_events);
                restore_floating_events(input, scene_events);
                restore_floating_events(input, popup_events);
                restore_floating_events(input, floating_events);
                return;
            }
        }
        if self.work_panel == Some(WorkPanel::Photos)
            && let Some(photos) = &mut self.photos
        {
            photos.controls.capture(input)
        } else if self.work_panel == Some(WorkPanel::Training)
            && let Some(training) = &mut self.training
        {
            training.capture(input);
        } else if self
            .budget_recovery
            .as_ref()
            .is_some_and(|recovery| recovery.visible)
        {
            // DLG-07 owns keyboard and pointer events until the card closes.
        } else {
            self.controls.capture(input);
        }
        // Restore after the dispatcher even when no input dispatcher exists,
        // so egui retains ownership of every event inside the VRAM card.
        restore_floating_events(input, vram_events);
        restore_floating_events(input, recovery_events);
        restore_floating_events(input, scene_events);
        restore_floating_events(input, popup_events);
        restore_floating_events(input, floating_events);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let current = frame.wgpu_render_state().expect("wgpu frame");
        assert!(
            Arc::ptr_eq(&self.renderer, &current.renderer),
            "foreign renderer"
        );
        self.poll_export(ui.ctx());
        if self.leaving.is_some() {
            if self.export_active() {
                egui::Modal::new(egui::Id::new("export.wait")).show(ui.ctx(), |ui| {
                    ui.spinner();
                    ui.label(self.tr("export.wait"));
                });
            } else if let Some(pending) = self.leaving.take() {
                self.perform_pending_exit(pending, ui.ctx());
            }
        }
        self.poll_save(ui.ctx());
        self.maybe_autosave(ui.ctx());
        self.poll_welcome_dialog(ui.ctx());
        // Recovery and media cards are overlays on the dark-room shell. Keep
        // the shell and its warning bar visible underneath instead of
        // returning early to an empty frame.
        let _recovery_card = self.project_recovery_card(ui.ctx());
        let _busy_card = self.busy_project_card(ui.ctx());
        let _media_card = self.media_reconnect_card(frame, ui.ctx());
        if let Some(session) = &mut self.export {
            session.poll();
        }
        if let Some(action) = self.exit_guard.show(
            ui.ctx(),
            self.preferences.language,
            self.exit_save_availability(),
        ) {
            match action {
                ExitAction::Cancel => {
                    self.save_in_flight = false;
                    self.shell.clear_open_after_discard();
                    self.recent_relocation = None;
                    self.exit_guard.clear();
                }
                ExitAction::Discard => {
                    if self.document.saving.is_some() {
                        self.exit_guard.set_error("exit.save_busy");
                    } else {
                        self.save_in_flight = false;
                        let pending = self.exit_guard.pending().expect("pending exit");
                        if !self.cancel_exit_tasks() {
                            // A failed safe-stop leaves the modal visible and
                            // keeps the project open for recovery.
                        } else if self.export_active() {
                            self.exit_guard.take();
                            self.cancel_export();
                            self.leaving = Some(pending);
                        } else {
                            self.exit_guard.take();
                            self.perform_pending_exit(pending, ui.ctx());
                        }
                    }
                }
                ExitAction::Save => {
                    if self.exit_save_availability().enabled && self.cancel_exit_tasks() {
                        self.begin_save(None, true, SaveSource::Close);
                    }
                }
            }
            ui.ctx().request_repaint();
        }
        if let Some(preview) = &self.drop_preview {
            let painter = ui.ctx().layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("pensieve.drop-intent-overlay"),
            ));
            let rect = ui.max_rect();
            let accent = if preview.unsupported.is_empty() {
                egui::Color32::from_rgb(59, 130, 246)
            } else {
                egui::Color32::from_rgb(239, 68, 68)
            };
            painter.rect_filled(
                rect,
                0.,
                egui::Color32::from_rgba_unmultiplied(9, 13, 20, 190),
            );
            let card = rect.shrink2(egui::vec2(56., 120.));
            painter.rect_filled(
                card,
                16.,
                egui::Color32::from_rgba_unmultiplied(24, 31, 44, 245),
            );
            painter.rect_stroke(
                card,
                16.,
                egui::Stroke::new(2., accent),
                egui::StrokeKind::Inside,
            );
            painter.text(
                card.center() - egui::vec2(0., 20.),
                egui::Align2::CENTER_CENTER,
                preview.message(),
                egui::TextStyle::Heading.resolve(ui.style()),
                egui::Color32::from_rgb(226, 232, 240),
            );
            painter.text(
                card.center() + egui::vec2(0., 20.),
                egui::Align2::CENTER_CENTER,
                "松手提交，拖离窗口或按 Esc 取消",
                egui::TextStyle::Body.resolve(ui.style()),
                egui::Color32::from_rgb(148, 163, 184),
            );
        }
        if let Some(action) = self.welcome_action.take() {
            match action {
                pensieve_ui::WelcomeAction::OpenFile => {
                    self.begin_welcome_dialog(None, frame, ui.ctx())
                }
                pensieve_ui::WelcomeAction::Card(card) => {
                    self.begin_welcome_dialog(Some(card), frame, ui.ctx())
                }
                pensieve_ui::WelcomeAction::MediaVideo => self.begin_welcome_dialog(
                    Some(pensieve_ui::WelcomeCard::MediaVideo),
                    frame,
                    ui.ctx(),
                ),
                pensieve_ui::WelcomeAction::Recent(path) => {
                    self.open_document(path, ui.ctx());
                }
                pensieve_ui::WelcomeAction::RemoveRecent(path) => {
                    self.preferences.remove_recent(&path);
                    if let Some(preferences) = &self.preference_file {
                        let _ = self.preferences.save(preferences);
                    }
                    ui.ctx().request_repaint();
                }
                pensieve_ui::WelcomeAction::Relocate(path) => {
                    self.recent_relocation = Some(path);
                    self.begin_welcome_dialog(
                        Some(pensieve_ui::WelcomeCard::Project),
                        frame,
                        ui.ctx(),
                    );
                }
            }
        }
        #[cfg(test)]
        {
            self.sampled = None;
            self.sampled_request = None;
            self.sampled_training = None;
        }
        if let Some(mut panel) = self.actions.take() {
            self.suspend_selection();
            self.controls.cancel();
            self.viewport.suspend();
            if panel.show(ui, self.viewer.gpu(), &self.brush, |_| true) {
                self.actions = Some(panel);
            }
            return;
        }
        if self.editor_escape {
            self.editor_escape = false;
            self.editor.take();
            self.close_editor(ui.ctx());
        }
        if let Some(mut editor) = self.editor.take() {
            let mut keep = true;
            egui::Window::new(self.tr("dock.edit_run"))
                .id(egui::Id::new("studio.edit-run"))
                .default_width(470.)
                .default_height(640.)
                .resizable(true)
                .show(ui.ctx(), |panel| {
                    keep = editor.show(
                        panel,
                        self.viewer.share_gpu(),
                        &self.brush,
                        self.preferences.language,
                    );
                });
            if keep {
                self.editor = Some(editor);
            } else {
                self.close_editor(ui.ctx());
            }
        }
        if self.active_work_panel() {
            self.suspend_selection();
        }
        if let Some(mut project) = self.project.take() {
            self.suspend_selection();
            self.controls.cancel();
            self.viewport.suspend();
            if project.show_with_language(ui, self.preferences.language) {
                self.project = Some(project);
            }
            return;
        }
        if self.input.is_some() && !self.shell.diagnostic {
            self.workspace(ui, current, frame);
        } else {
            self.diagnostics(ui, current);
            if self.overwrite.is_some() {
                self.overwrite_modal(ui.ctx());
            } else if self.export.is_some() {
                self.export_modal(ui.ctx());
            }
        }
        self.budget_recovery_card(ui);
        self.replace_confirmation_modal(ui.ctx());
        if let Some(session) = &mut self.export
            && session.browse
        {
            let key = match session.draft.format {
                pensieve_ui::export::Format::Ply => "export.ply",
                _ => "export.sog",
            };
            let filter = pensieve_ui::i18n::text(key, self.preferences.language).unwrap();
            session.launch(frame, ui.ctx(), filter);
        }
    }
}

impl Studio {
    fn show_work_panel(&mut self, ui: &mut egui::Ui, current: &egui_wgpu::RenderState) {
        let Some(panel) = self.work_panel else {
            return;
        };
        egui::Frame::NONE
            .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 30, 248))
            .show(ui, |area| match panel {
                WorkPanel::Photos => {
                    self.controls.cancel();
                    self.viewport.suspend();
                    if let Some(mut workspace) = self.photos.take() {
                        if workspace.show(area, current, self) {
                            if workspace.take_hide_requested() {
                                self.work_panel = None;
                            }
                            self.photos = Some(workspace);
                        } else {
                            self.work_panel = None;
                        }
                    }
                }
                WorkPanel::Training => {
                    self.controls.cancel();
                    self.viewport.suspend();
                    if let Some(workspace) = &mut self.training {
                        match workspace.show(
                            area,
                            current,
                            self.viewer.share_gpu(),
                            &self.brush,
                            self.preferences.language,
                        ) {
                            Err(()) => {
                                self.training = None;
                                self.work_panel = None;
                            }
                            Ok(None) => {
                                if workspace.take_hide_requested() {
                                    self.work_panel = None;
                                }
                            }
                            Ok(Some((rect, image, lease))) => {
                                if workspace.take_hide_requested() {
                                    self.work_panel = None;
                                }
                                #[cfg(test)]
                                {
                                    self.sampled_training = workspace.shown_request().cloned();
                                }
                                area.painter().add(egui_wgpu::Callback::new_paint_callback(
                                    rect,
                                    Completion {
                                        owner: self.owner.clone(),
                                        completed: self.completed.clone(),
                                        image,
                                        lease: Some(Arc::new(lease)),
                                    },
                                ));
                            }
                        }
                    }
                }
                WorkPanel::Inspection => {
                    self.controls.cancel();
                    self.viewport.suspend();
                    if let Some(panel) = &mut self.inspection
                        && !panel.show_with_language(area, self.preferences.language)
                    {
                        self.inspection = None;
                        self.work_panel = None;
                    }
                }
            });
    }

    fn retain_live_selections(&mut self) {
        self.selections.retain(|node, _| {
            self.viewer
                .project()
                .and_then(|project| project.nodes().get(node))
                .and_then(|scene_node| match scene_node.kind {
                    NodeKind::Instance(asset) => Some(asset),
                    NodeKind::Group | NodeKind::Camera | NodeKind::CropVolume => None,
                })
                .is_some_and(|asset| {
                    self.viewer
                        .gpu()
                        .asset_status(asset)
                        .is_ok_and(|status| status.references > 0)
                })
        });
    }

    // The original inspector remains accessible via Developer. Embedders
    // without a scoped dispatcher also use its native camera bindings.
    fn diagnostics(&mut self, ui: &mut egui::Ui, current: &egui_wgpu::RenderState) {
        self.shell.scene_rect = None;
        if self.input.is_some() && ui.button("Back to Studio").clicked() {
            self.shell.diagnostic = false;
        }
        self.import_ui(ui);
        if self.assets_open {
            let blocked = self.asset_blocked();
            egui::Window::new("Scene assets")
                .default_pos(egui::pos2(252., 90.))
                .default_height(640.)
                .open(&mut self.assets_open)
                .vscroll(true)
                .show(ui.ctx(), |ui| {
                    if let Some(reason) = blocked {
                        ui.label(
                            pensieve_ui::i18n::text(reason, self.preferences.language).unwrap(),
                        );
                    } else {
                        self.asset_panel
                            .show(ui, &mut self.viewer, &self.brush, &mut self.next);
                    }
                });
        }
        self.retain_live_selections();
        if self.active_work_panel() {
            self.show_work_panel(ui, current);
        } else {
            self.draw_view(ui, current, true);
        }
    }

    fn focus_bounds(
        &self,
        explicit: Option<pensieve_application::viewer::SceneNodeId>,
    ) -> (Option<WorldBounds>, Option<WorldBounds>) {
        let rows = self.viewer.rows();
        let mut selected = std::collections::BTreeSet::new();
        if let Some(id) = explicit {
            selected.insert(id);
        } else {
            selected.extend(self.targets.selected().iter().copied());
        }
        let mut target_ids = std::collections::BTreeSet::new();
        for (index, row) in rows.iter().enumerate() {
            if !selected.contains(&row.id) {
                continue;
            }
            if matches!(row.node.kind, NodeKind::Instance(_)) {
                target_ids.insert(row.id);
                continue;
            }
            if row.node.kind == NodeKind::Group {
                for child in rows.iter().skip(index + 1) {
                    if child.depth <= row.depth {
                        break;
                    }
                    if matches!(child.node.kind, NodeKind::Instance(_)) {
                        target_ids.insert(child.id);
                    }
                }
            }
        }
        let target_ids = if target_ids.is_empty() && explicit.is_none() {
            rows.iter()
                .filter(|row| row.effective && matches!(row.node.kind, NodeKind::Instance(_)))
                .map(|row| row.id)
                .collect()
        } else {
            target_ids
        };
        let scene_ids: std::collections::BTreeSet<_> = rows
            .iter()
            .filter(|row| row.effective && matches!(row.node.kind, NodeKind::Instance(_)))
            .map(|row| row.id)
            .collect();
        let project = self.viewer.project();
        let collect = |ids: &std::collections::BTreeSet<_>| {
            let project = project?;
            let mut points = Vec::new();
            for id in ids {
                let Some(row) = project.nodes().get(id) else {
                    continue;
                };
                let NodeKind::Instance(asset) = row.kind else {
                    continue;
                };
                let Some(state) = project.instance(*id).ok() else {
                    continue;
                };
                let matrix = state.local.matrix().to_cols_array();
                let Some(host) = self.assets.get(asset) else {
                    continue;
                };
                for point in host.points().parameters().transforms().as_chunks::<10>().0 {
                    let x = f64::from(point[0]);
                    let y = f64::from(point[1]);
                    let z = f64::from(point[2]);
                    let center = [
                        f64::from(matrix[0]) * x
                            + f64::from(matrix[4]) * y
                            + f64::from(matrix[8]) * z
                            + f64::from(matrix[12]),
                        f64::from(matrix[1]) * x
                            + f64::from(matrix[5]) * y
                            + f64::from(matrix[9]) * z
                            + f64::from(matrix[13]),
                        f64::from(matrix[2]) * x
                            + f64::from(matrix[6]) * y
                            + f64::from(matrix[10]) * z
                            + f64::from(matrix[14]),
                    ];
                    let radius = 2. * f64::from(point[7].max(point[8]).max(point[9])).exp();
                    if !center.iter().all(|value| value.is_finite()) || !radius.is_finite() {
                        continue;
                    }
                    for x in [-radius, radius] {
                        for y in [-radius, radius] {
                            for z in [-radius, radius] {
                                points.push([center[0] + x, center[1] + y, center[2] + z]);
                            }
                        }
                    }
                }
            }
            Navigation::bounds_from_points(points)
        };
        (collect(&target_ids), collect(&scene_ids))
    }

    fn apply_hud_actions(&mut self, live: Navigation) -> Navigation {
        let actions = self.hud.take_actions();
        for action in actions {
            match action {
                pensieve_ui::hud::Action::Focus => {
                    let (target, scene) = self.focus_bounds(None);
                    if let Some(target) = target
                        && let Some(dispatch) = &mut self.input
                    {
                        let current = dispatch.camera();
                        dispatch.set_camera(current.focused_arrays(Some(target), scene));
                    }
                }
                pensieve_ui::hud::Action::Reset => {
                    if let Some(dispatch) = &mut self.input {
                        dispatch.set_camera(Navigation::default());
                    }
                }
                pensieve_ui::hud::Action::Preset(preset) => {
                    if let Some(dispatch) = &mut self.input {
                        dispatch.set_camera(preset.target(dispatch.camera()));
                    }
                }
                pensieve_ui::hud::Action::Orbit { yaw, pitch } => {
                    if let Some(dispatch) = &mut self.input {
                        dispatch.interrupt_camera();
                        let mut next = dispatch.camera();
                        next.orbit(yaw, pitch);
                        dispatch.set_camera_immediate(next);
                    }
                }
                pensieve_ui::hud::Action::Projection(projection) => {
                    if let Some(dispatch) = &mut self.input {
                        dispatch.set_projection(projection);
                    }
                }
                pensieve_ui::hud::Action::Fly(enabled) => {
                    if let Some(dispatch) = &mut self.input {
                        dispatch.set_fly(enabled);
                    }
                }
            }
        }
        self.input
            .as_ref()
            .map_or(live, |dispatch| dispatch.camera())
    }

    fn paint_gizmo_overlay(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        displayed: &ModelRequest,
        bounds: Option<([f64; 3], [f64; 3])>,
    ) {
        if !self.shell.is_edit_mode() || self.scene_read_only() {
            return;
        }
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            return;
        };
        let Some((transform_modifier, mut transform)) = self
            .editor_document
            .as_ref()
            .and_then(|document| document.document.live().editor(node.0).ok())
            .and_then(|state| {
                state.modifiers.nodes().iter().find_map(|entry| {
                    if !entry.enabled {
                        return None;
                    }
                    match entry.modifier {
                        pensieve_scene::modifiers::Modifier::Transform(value) => {
                            Some((entry.id, value))
                        }
                        _ => None,
                    }
                })
            })
        else {
            return;
        };
        if let Some(ViewportDrag::Gizmo {
            node: drag_node,
            modifier,
            current: pensieve_scene::modifiers::Modifier::Transform(value),
            ..
        }) = &self.viewport_drag
            && *drag_node == node
            && *modifier == transform_modifier
        {
            transform = *value;
        }
        if let Some(preview) = &self.modifier_preview
            && preview.node == node
            && preview.modifier == transform_modifier
            && let pensieve_scene::modifiers::Modifier::Transform(value) = preview.value
        {
            transform = value;
        }
        let Some((lo, hi)) = bounds else {
            return;
        };
        let size = [rect.width().max(1.) as u32, rect.height().max(1.) as u32];
        let Ok(camera) = displayed.navigation().camera(
            size,
            Some((
                pensieve_scene::DVec3::from_array(lo),
                pensieve_scene::DVec3::from_array(hi),
            )),
        ) else {
            return;
        };
        let frustum = pensieve_viewport::Frustum(camera);
        let [width, height] = camera.intrinsics.size().to_array();
        let project = |point: pensieve_scene::DVec3| {
            frustum.project(point).ok().map(|projection| {
                rect.left_top()
                    + egui::vec2(
                        projection.pixel.x as f32 / width as f32 * rect.width(),
                        projection.pixel.y as f32 / height as f32 * rect.height(),
                    )
            })
        };
        let colors = [
            egui::Color32::from_rgb(220, 70, 70),
            egui::Color32::from_rgb(80, 205, 110),
            egui::Color32::from_rgb(80, 145, 235),
        ];
        let axes = [
            pensieve_viewport::gizmo::Axis::X,
            pensieve_viewport::gizmo::Axis::Y,
            pensieve_viewport::gizmo::Axis::Z,
        ];
        let mut handles = Vec::new();
        match self.gizmo_tool {
            GizmoTool::Translate => {
                handles.extend(
                    axes.into_iter()
                        .map(pensieve_viewport::gizmo::Handle::Translate),
                );
                handles.extend(
                    axes.into_iter()
                        .map(pensieve_viewport::gizmo::Handle::TranslatePlane),
                );
            }
            GizmoTool::Rotate => {
                handles.extend(
                    axes.into_iter()
                        .map(pensieve_viewport::gizmo::Handle::Rotate),
                );
            }
            GizmoTool::Scale => {
                handles.extend(
                    axes.into_iter()
                        .map(pensieve_viewport::gizmo::Handle::Scale),
                );
                handles.push(pensieve_viewport::gizmo::Handle::UniformScale);
            }
        }
        for (index, handle) in handles.into_iter().enumerate() {
            let color = colors[index % colors.len()];
            let Ok(geometry) = handle.geometry_in_space(transform, 1., self.gizmo_space) else {
                continue;
            };
            match geometry {
                pensieve_viewport::gizmo::Geometry::Segment { origin, tip } => {
                    if let (Some(start), Some(end)) = (project(origin), project(tip)) {
                        painter.line_segment([start, end], (2., color));
                    }
                }
                pensieve_viewport::gizmo::Geometry::Ring {
                    center,
                    normal,
                    radius,
                } => {
                    let Some(u) = normal
                        .cross(pensieve_scene::DVec3::X)
                        .try_normalize()
                        .or_else(|| normal.cross(pensieve_scene::DVec3::Y).try_normalize())
                    else {
                        continue;
                    };
                    let v = normal.cross(u).normalize();
                    let points = (0..64)
                        .filter_map(|step| {
                            let angle = std::f64::consts::TAU * f64::from(step) / 64.;
                            project(center + radius * (u * angle.cos() + v * angle.sin()))
                        })
                        .collect::<Vec<_>>();
                    for pair in points.windows(2) {
                        painter.line_segment([pair[0], pair[1]], (2., color));
                    }
                    if let (Some(first), Some(last)) = (points.first(), points.last()) {
                        painter.line_segment([*last, *first], (2., color));
                    }
                }
                pensieve_viewport::gizmo::Geometry::Plane { origin, u, v, .. } => {
                    let points = [origin, origin + u, origin + u + v, origin + v];
                    let Some(points) = points.map(project).into_iter().collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    for pair in points.windows(2) {
                        painter.line_segment([pair[0], pair[1]], (2., color));
                    }
                    painter.line_segment([points[3], points[0]], (2., color));
                }
            }
        }
    }

    fn paint_crop_handles(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        displayed: &ModelRequest,
        bounds: Option<([f64; 3], [f64; 3])>,
    ) {
        if !self.shell.is_edit_mode() || self.scene_read_only() || !self.crop_wireframe {
            return;
        }
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            return;
        };
        let Some((lo, hi)) = bounds else {
            return;
        };
        let size = [rect.width().max(1.) as u32, rect.height().max(1.) as u32];
        let Ok(camera) = displayed.navigation().camera(
            size,
            Some((
                pensieve_scene::DVec3::from_array(lo),
                pensieve_scene::DVec3::from_array(hi),
            )),
        ) else {
            return;
        };
        let frustum = pensieve_viewport::Frustum(camera);
        let [width, height] = camera.intrinsics.size().to_array();
        let project = |point: [f64; 3]| {
            frustum
                .project(pensieve_scene::DVec3::from_array(point))
                .ok()
                .map(|projection| {
                    rect.left_top()
                        + egui::vec2(
                            projection.pixel.x as f32 / width as f32 * rect.width(),
                            projection.pixel.y as f32 / height as f32 * rect.height(),
                        )
                })
        };
        let Some(state) = self
            .editor_document
            .as_ref()
            .and_then(|document| document.document.live().editor(node.0).ok())
        else {
            return;
        };
        for entry in state.modifiers.nodes() {
            if !entry.enabled {
                continue;
            }
            let pensieve_scene::modifiers::Modifier::Crop(mut volume) = entry.modifier else {
                continue;
            };
            if let Some(ViewportDrag::Crop {
                node: drag_node,
                modifier,
                current: pensieve_scene::modifiers::Modifier::Crop(value),
                ..
            }) = &self.viewport_drag
                && *drag_node == node
                && *modifier == entry.id
            {
                volume = *value;
            }
            if let Some(preview) = &self.modifier_preview
                && preview.node == node
                && preview.modifier == entry.id
                && let pensieve_scene::modifiers::Modifier::Crop(value) = preview.value
            {
                volume = value;
            }
            let Ok(handles) = pensieve_viewport::crop::CropGeometry::handles(volume) else {
                continue;
            };
            for handle in handles {
                if let Some(position) = project(handle.position) {
                    let color = match handle.handle {
                        pensieve_viewport::crop::CropHandle::Corner(_) => {
                            egui::Color32::from_rgb(245, 195, 70)
                        }
                        pensieve_viewport::crop::CropHandle::Face { .. } => {
                            egui::Color32::from_rgb(235, 150, 55)
                        }
                    };
                    painter.rect_filled(
                        egui::Rect::from_center_size(position, egui::vec2(8., 8.)),
                        1.,
                        color,
                    );
                }
            }
        }
    }

    fn viewport_screen_point(&self, point: pensieve_scene::DVec3) -> Option<egui::Pos2> {
        let rect = self.viewport_rect?;
        let frustum = self.viewport.sampled_camera?;
        let projection = frustum.project(point).ok()?;
        let [width, height] = frustum.0.intrinsics.size().to_array();
        Some(
            rect.left_top()
                + egui::vec2(
                    projection.pixel.x as f32 / width.max(1) as f32 * rect.width(),
                    projection.pixel.y as f32 / height.max(1) as f32 * rect.height(),
                ),
        )
    }

    fn viewport_ray(&self, position: egui::Pos2) -> Option<pensieve_viewport::Ray> {
        let rect = self.viewport_rect?;
        let frustum = self.viewport.sampled_camera?;
        if !rect.contains(position) {
            return None;
        }
        let [width, height] = frustum.0.intrinsics.size().to_array();
        let pixel = pensieve_scene::DVec2::new(
            f64::from(position.x - rect.left()) * f64::from(width) / f64::from(rect.width()),
            f64::from(position.y - rect.top()) * f64::from(height) / f64::from(rect.height()),
        );
        frustum.ray(pixel).ok()
    }

    fn point_segment_distance(point: egui::Pos2, start: egui::Pos2, end: egui::Pos2) -> f32 {
        let segment = end - start;
        let length_squared = segment.length_sq();
        if length_squared <= f32::EPSILON {
            return point.distance(start);
        }
        let t = ((point - start).dot(segment) / length_squared).clamp(0., 1.);
        point.distance(start + segment * t)
    }

    fn pointer_hit(&self, position: egui::Pos2) -> Option<PointerHit> {
        let node = self.targets.active().or(self.viewer.preview())?;
        let state = self
            .editor_document
            .as_ref()?
            .document
            .live()
            .editor(node.0)
            .ok()?;
        let mut best: Option<(f32, PointerHit)> = None;
        for entry in state.modifiers.nodes() {
            if !entry.enabled {
                continue;
            }
            match entry.modifier {
                pensieve_scene::modifiers::Modifier::Transform(transform) => {
                    let axes = [
                        pensieve_viewport::gizmo::Axis::X,
                        pensieve_viewport::gizmo::Axis::Y,
                        pensieve_viewport::gizmo::Axis::Z,
                    ];
                    let mut handles = Vec::new();
                    match self.gizmo_tool {
                        GizmoTool::Translate => {
                            handles.extend(
                                axes.into_iter()
                                    .map(pensieve_viewport::gizmo::Handle::Translate),
                            );
                            handles.extend(
                                axes.into_iter()
                                    .map(pensieve_viewport::gizmo::Handle::TranslatePlane),
                            );
                        }
                        GizmoTool::Rotate => {
                            handles.extend(
                                axes.into_iter()
                                    .map(pensieve_viewport::gizmo::Handle::Rotate),
                            );
                        }
                        GizmoTool::Scale => {
                            handles.extend(
                                axes.into_iter()
                                    .map(pensieve_viewport::gizmo::Handle::Scale),
                            );
                            handles.push(pensieve_viewport::gizmo::Handle::UniformScale);
                        }
                    }
                    let mut transform = transform;
                    if let Some(ViewportDrag::Gizmo {
                        node: drag_node,
                        modifier,
                        current: pensieve_scene::modifiers::Modifier::Transform(value),
                        ..
                    }) = &self.viewport_drag
                        && *drag_node == node
                        && *modifier == entry.id
                    {
                        transform = *value;
                    }
                    if let Some(preview) = &self.modifier_preview
                        && preview.node == node
                        && preview.modifier == entry.id
                        && let pensieve_scene::modifiers::Modifier::Transform(value) = preview.value
                    {
                        transform = value;
                    }
                    for handle in handles {
                        let Ok(geometry) =
                            handle.geometry_in_space(transform, 1., self.gizmo_space)
                        else {
                            continue;
                        };
                        let distance = match geometry {
                            pensieve_viewport::gizmo::Geometry::Segment { origin, tip } => {
                                let (Some(start), Some(end)) = (
                                    self.viewport_screen_point(origin),
                                    self.viewport_screen_point(tip),
                                ) else {
                                    continue;
                                };
                                Self::point_segment_distance(position, start, end)
                            }
                            pensieve_viewport::gizmo::Geometry::Ring {
                                center,
                                normal,
                                radius,
                            } => {
                                let Some(u) = normal
                                    .cross(pensieve_scene::DVec3::X)
                                    .try_normalize()
                                    .or_else(|| {
                                        normal.cross(pensieve_scene::DVec3::Y).try_normalize()
                                    })
                                else {
                                    continue;
                                };
                                let v = normal.cross(u).normalize();
                                let points = (0..64)
                                    .filter_map(|step| {
                                        let angle = std::f64::consts::TAU * f64::from(step) / 64.;
                                        self.viewport_screen_point(
                                            center + radius * (u * angle.cos() + v * angle.sin()),
                                        )
                                    })
                                    .collect::<Vec<_>>();
                                let distance = points
                                    .windows(2)
                                    .map(|pair| {
                                        Self::point_segment_distance(position, pair[0], pair[1])
                                    })
                                    .fold(f32::MAX, f32::min);
                                if let (Some(first), Some(last)) = (points.first(), points.last()) {
                                    distance
                                        .min(Self::point_segment_distance(position, *last, *first))
                                } else {
                                    distance
                                }
                            }
                            pensieve_viewport::gizmo::Geometry::Plane { origin, u, v, .. } => {
                                let (Some(center), Some(edge_u), Some(edge_v)) = (
                                    self.viewport_screen_point(origin),
                                    self.viewport_screen_point(origin + u),
                                    self.viewport_screen_point(origin + v),
                                ) else {
                                    continue;
                                };
                                position
                                    .distance(center)
                                    .min(position.distance(edge_u))
                                    .min(position.distance(edge_v))
                            }
                        };
                        let hit = PointerHit::Gizmo {
                            modifier: entry.id,
                            handle,
                            transform,
                        };
                        if distance <= 18. && best.is_none_or(|(old, _)| distance < old) {
                            best = Some((distance, hit));
                        }
                    }
                }
                pensieve_scene::modifiers::Modifier::Crop(volume) => {
                    let mut volume = volume;
                    if let Some(ViewportDrag::Crop {
                        node: drag_node,
                        modifier,
                        current: pensieve_scene::modifiers::Modifier::Crop(value),
                        ..
                    }) = &self.viewport_drag
                        && *drag_node == node
                        && *modifier == entry.id
                    {
                        volume = *value;
                    }
                    if let Some(preview) = &self.modifier_preview
                        && preview.node == node
                        && preview.modifier == entry.id
                        && let pensieve_scene::modifiers::Modifier::Crop(value) = preview.value
                    {
                        volume = value;
                    }
                    let Ok(handles) = pensieve_viewport::crop::CropGeometry::handles(volume) else {
                        continue;
                    };
                    for point in handles {
                        let Some(screen) = self.viewport_screen_point(
                            pensieve_scene::DVec3::from_array(point.position),
                        ) else {
                            continue;
                        };
                        let distance = position.distance(screen);
                        let hit = PointerHit::Crop {
                            modifier: entry.id,
                            handle: point.handle,
                            volume,
                        };
                        if distance <= 14. && best.is_none_or(|(old, _)| distance <= old) {
                            best = Some((distance, hit));
                        }
                    }
                }
                _ => {}
            }
        }
        best.map(|(_, hit)| hit)
    }

    fn begin_viewport_drag(&mut self, position: egui::Pos2, modifiers: egui::Modifiers) {
        if self.scene_read_only() || self.viewport_drag.is_some() {
            return;
        }
        let Some(start) = self.viewport_ray(position) else {
            return;
        };
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            return;
        };
        let Some(hit) = self.pointer_hit(position) else {
            return;
        };
        match hit {
            PointerHit::Gizmo {
                modifier,
                handle,
                transform,
            } => {
                let snap_step = match self.gizmo_tool {
                    GizmoTool::Rotate => Some(std::f64::consts::PI / 6.),
                    GizmoTool::Translate | GizmoTool::Scale => Some(0.25),
                };
                let snap = modifiers.ctrl.then_some(snap_step).flatten();
                self.viewport_drag = Some(ViewportDrag::Gizmo {
                    node,
                    modifier,
                    handle,
                    space: self.gizmo_space,
                    size: 1.,
                    start,
                    initial: pensieve_scene::modifiers::Modifier::Transform(transform),
                    current: pensieve_scene::modifiers::Modifier::Transform(transform),
                    snap,
                    fine: modifiers.shift,
                });
            }
            PointerHit::Crop {
                modifier,
                handle,
                volume,
            } => {
                self.viewport_drag = Some(ViewportDrag::Crop {
                    node,
                    modifier,
                    handle,
                    start,
                    initial: pensieve_scene::modifiers::Modifier::Crop(volume),
                    current: pensieve_scene::modifiers::Modifier::Crop(volume),
                });
            }
        }
    }

    fn update_viewport_drag(&mut self, position: egui::Pos2) {
        let Some(current_ray) = self.viewport_ray(position) else {
            return;
        };
        let Some(drag) = self.viewport_drag.clone() else {
            return;
        };
        match drag {
            ViewportDrag::Gizmo {
                node,
                modifier,
                handle,
                space,
                size,
                start,
                current: _,
                snap,
                fine,
                ..
            } => {
                let Some((scene, value)) = self.preview_gizmo_value(
                    node,
                    modifier,
                    handle,
                    space,
                    size,
                    start,
                    snap,
                    fine,
                    current_ray,
                ) else {
                    return;
                };
                if let Some(ViewportDrag::Gizmo { current, .. }) = self.viewport_drag.as_mut() {
                    *current = value;
                }
                self.evaluated_instances
                    .insert(node, std::sync::Arc::new(scene));
            }
            ViewportDrag::Crop {
                node,
                modifier,
                handle,
                start,
                initial,
                ..
            } => {
                let pensieve_scene::modifiers::Modifier::Crop(volume) = initial else {
                    return;
                };
                if let Ok(value) = pensieve_viewport::crop::CropGeometry::resize_from_rays(
                    volume,
                    handle,
                    start,
                    current_ray,
                ) {
                    let value = pensieve_scene::modifiers::Modifier::Crop(value);
                    let Some(scene) = self.preview_modifier_evaluation(node, modifier, &value)
                    else {
                        return;
                    };
                    if let Some(ViewportDrag::Crop { current, .. }) = self.viewport_drag.as_mut() {
                        *current = value;
                    }
                    self.evaluated_instances
                        .insert(node, std::sync::Arc::new(scene));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn preview_gizmo_value(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
        modifier: pensieve_scene::modifiers::ModifierId,
        handle: pensieve_viewport::gizmo::Handle,
        space: pensieve_viewport::gizmo::GizmoSpace,
        size: f64,
        start: pensieve_viewport::Ray,
        snap: Option<f64>,
        fine: bool,
        current: pensieve_viewport::Ray,
    ) -> Option<(
        pensieve_scene::EvaluatedScene,
        pensieve_scene::modifiers::Modifier,
    )> {
        let document = self.editor_document.as_ref()?;
        let version = document.document.instance_version(node.0).ok()?;
        let points = document.document.points(version).ok()?;
        let state = document.document.live().editor(node.0).ok()?;
        let mut stack = state.modifiers.clone();
        let result = (|| {
            let mut operation = pensieve_viewport::gizmo::Drag::begin_in_space(
                &mut stack, modifier, handle, size, start, space,
            )?;
            if let Some(step) = snap {
                operation = operation.with_snap(step)?;
            }
            let mut operation = operation.with_fine_nudge(fine);
            let scene = operation.update(points, current)?;
            let value = stack
                .nodes()
                .iter()
                .find(|entry| entry.id == modifier)
                .map(|entry| entry.modifier.clone())
                .ok_or(pensieve_viewport::gizmo::DragError::MissingTransform(
                    modifier,
                ))?;
            Ok::<_, pensieve_viewport::gizmo::DragError>((scene, value))
        })();
        result.ok()
    }

    fn preview_modifier_evaluation(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
        modifier: pensieve_scene::modifiers::ModifierId,
        value: &pensieve_scene::modifiers::Modifier,
    ) -> Option<pensieve_scene::EvaluatedScene> {
        let document = self.editor_document.as_ref()?;
        let version = document.document.instance_version(node.0).ok()?;
        let points = document.document.points(version).ok()?;
        let mut stack = document
            .document
            .live()
            .editor(node.0)
            .ok()?
            .modifiers
            .clone();
        stack.set_modifier(modifier, value.clone()).ok()?;
        stack.evaluate(points).ok()
    }

    fn finish_viewport_drag(&mut self) {
        let Some(drag) = self.viewport_drag.take() else {
            return;
        };
        let (node, modifier, initial, current) = match drag {
            ViewportDrag::Gizmo {
                node,
                modifier,
                initial,
                current,
                ..
            }
            | ViewportDrag::Crop {
                node,
                modifier,
                initial,
                current,
                ..
            } => (node, modifier, initial, current),
        };
        if initial == current {
            let _ = self.refresh_evaluated_instances([node]);
            return;
        }
        let Some(target) = self
            .editor_document
            .as_ref()
            .and_then(|document| document.document.target(node.0).ok())
        else {
            return;
        };
        self.commit_modifier_adjustment(
            node,
            pensieve_editor::ModifierAdjustment::Update {
                target,
                modifier,
                value: current,
                merge_key: None,
            },
        );
    }

    fn cancel_viewport_drag(&mut self) {
        let Some(drag) = self.viewport_drag.take() else {
            return;
        };
        let node = match drag {
            ViewportDrag::Gizmo { node, .. } | ViewportDrag::Crop { node, .. } => node,
        };
        if let Err(error) = self.refresh_evaluated_instances([node]) {
            self.error = Some(error);
        }
        if let Some(dispatch) = &mut self.input
            && dispatch.capture == Some(pensieve_studio::input::Capture::Gizmo)
        {
            dispatch.capture = None;
        }
    }

    fn process_viewport_pointer_events(&mut self, ctx: &egui::Context) {
        let events = std::mem::take(&mut self.pending_pointer_events);
        for event in events {
            match event {
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers,
                } => self.begin_viewport_drag(pos, modifiers),
                egui::Event::PointerMoved(pos) if self.viewport_drag.is_some() => {
                    self.update_viewport_drag(pos)
                }
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    ..
                } if self.viewport_drag.is_some() => {
                    self.update_viewport_drag(pos);
                    self.finish_viewport_drag();
                }
                egui::Event::PointerGone if self.viewport_drag.is_some() => {
                    self.cancel_viewport_drag();
                }
                _ => {}
            }
        }
        if self.viewport_drag.is_some() {
            ctx.request_repaint();
        }
    }

    fn draw_view(&mut self, ui: &mut egui::Ui, current: &egui_wgpu::RenderState, diagnostic: bool) {
        // The timeline button and queued commands run after the raw hook.
        // Sample again before applying any HUD actions or submitting a frame.
        let playing = self.shell.playing();
        if let Some(dispatch) = &mut self.input {
            dispatch.set_projection_locked(playing);
        }
        let (rect, image, lease) = if let Some(mut visible) = self.viewer.visible() {
            if diagnostic {
                let compact = ui.available_width() < 720.;
                let scene_label = self.tr("scene.overview");
                let visible_label = self.tr("scene.visible");
                let visible_hotkey_label = self.tr("scene.visible_hotkey");
                let select_label = self.tr("scene.select");
                let select_hint = self.tr("scene.select_hint");
                let navigation_label = self.tr("scene.navigation");
                let navigation_studio = self.tr("scene.navigation_studio");
                let navigation_diagnostic = self.tr("scene.navigation_diagnostic");
                ui.horizontal(|ui| {
                    if compact {
                        ui.toggle_value(&mut self.compact_scene, scene_label);
                    }
                    let clicked = ui
                        .checkbox(
                            &mut visible,
                            if self.input.is_some() {
                                visible_label
                            } else {
                                visible_hotkey_label
                            },
                        )
                        .changed();
                    if self.preferences.overlays.centers || self.has_selected_points_for_view() {
                        let mut center_alpha = self.preferences.overlays.centers_alpha;
                        if ui
                            .add(
                                egui::Slider::new(&mut center_alpha, 20..=100).text(
                                    pensieve_ui::i18n::text(
                                        "overlay.opacity",
                                        self.preferences.language,
                                    )
                                    .unwrap(),
                                ),
                            )
                            .changed()
                        {
                            self.update_overlays(pensieve_ui::hud::Overlays {
                                centers_alpha: center_alpha,
                                ..self.preferences.overlays
                            });
                        }
                    }
                    let toggle = self.input.is_none()
                        && !ui.ctx().egui_wants_keyboard_input()
                        && ui.input(|i| i.key_pressed(egui::Key::V));
                    if toggle && !clicked {
                        visible = !visible;
                    }
                    if (clicked || toggle)
                        && let Some(id) = self.viewer.preview()
                        && let Err(e) = self.viewer.set_view_visibility(id, visible)
                    {
                        self.error = Some(e.to_string());
                    }
                    if self.viewer.all_effectively_hidden()
                        && ui.button(self.tr("scene.restore_all_visibility")).clicked()
                    {
                        self.viewer.restore_all_view_visibility();
                    }
                    ui.toggle_value(&mut self.selecting, select_label)
                        .on_hover_text(select_hint);
                    ui.label(navigation_label)
                        .on_hover_text(if self.input.is_some() {
                            navigation_studio
                        } else {
                            navigation_diagnostic
                        });
                });
                // Standalone inspector embedders have no command dispatcher.
                // Use their native binding with the same grid preference.
                if self.input.is_none()
                    && self.export.is_none()
                    && !ui.ctx().egui_wants_keyboard_input()
                    && !egui::Popup::is_any_open(ui.ctx())
                    && !ui.ctx().memory(|m| m.top_modal_layer().is_some())
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::G))
                {
                    self.update_overlays(pensieve_ui::hud::Overlays {
                        grid: !self.preferences.overlays.grid,
                        ..self.preferences.overlays
                    });
                }
                let read_only = self.scene_read_only();
                let export_active = self.export_active();
                let actions = pensieve_ui::scene::scene_panels_with_state(
                    ui,
                    &mut self.viewer,
                    pensieve_ui::scene::ScenePanelState {
                        compact_open: self.compact_scene,
                        collapsed: &self.shell.collapsed_groups,
                        rect: &mut self.shell.scene_rect,
                        rename: &mut self.shell.rename,
                        export_active,
                    },
                    self.targets.selected(),
                    self.targets.active(),
                    read_only,
                    self.preferences.language,
                );
                match actions {
                    Ok(actions) => self.apply_scene_actions(ui, actions),
                    Err(error) => self.error = Some(error),
                }
            }
            // A diagnostic menu can delete the last preview in this pass.
            let Some(node) = self.viewer.preview() else {
                self.viewport.suspend();
                return;
            };
            let preview_effective = self.viewer.preview().is_some_and(|preview| {
                self.viewer.rows().into_iter().any(|row| {
                    row.id == preview
                        && row.effective
                        && matches!(row.node.kind, NodeKind::Instance(_))
                })
            });
            let inspect_mode = self.input.as_ref().is_some_and(|dispatch| {
                matches!(dispatch.context.mode, pensieve_ui::commands::Mode::Inspect)
            });
            let editing = self
                .viewer
                .request([1, 1])
                .and_then(|r| r.asset())
                .filter(|_| {
                    preview_effective
                        && self.selecting
                        && self.export.is_none()
                        && (diagnostic || !self.shell.covered())
                });
            if (editing.is_none() && !inspect_mode) || self.active != Some(node) {
                self.suspend_selection();
            }
            // Inspect keeps the native viewport as the layout owner, while a
            // ClickViewport is injected for the real picking mode used by N.
            if inspect_mode
                && !self.selections.contains_key(&node)
                && let Some(asset) = self.viewer.request([1, 1]).and_then(|r| r.asset())
                && let Some(host) = self.assets.get(asset)
            {
                match pensieve_ui::selection::ClickViewport::new(host) {
                    Ok(mut tool) => {
                        tool.set_tool(self.selection_tool);
                        tool.set_locked(inspect_mode);
                        self.selections.insert(node, tool);
                    }
                    Err(e) => {
                        self.notice = Some(e.to_string());
                    }
                }
            }
            if let Some(asset) = editing {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    self.selections.entry(node)
                {
                    let Some(host) = self.assets.get(asset) else {
                        return;
                    };
                    match pensieve_ui::selection::ClickViewport::new(host) {
                        Ok(mut tool) => {
                            tool.set_tool(self.selection_tool);
                            tool.set_locked(inspect_mode);
                            slot.insert(tool);
                        }
                        Err(e) => {
                            ui.label(e.to_string());
                            return;
                        }
                    }
                }
                if diagnostic {
                    self.selections.get_mut(&node).unwrap().controls(ui, node);
                }
            }
            if let Some(tool) = self.selections.get_mut(&node) {
                tool.set_locked(inspect_mode);
                tool.set_language(self.preferences.language);
                if let Some(dispatch) = &mut self.input
                    && let Some(delta) = dispatch.take_brush_radius_delta()
                {
                    tool.adjust_radius(delta);
                }
                self.selection_tool = tool.tool();
            }
            let ppp = ui.ctx().pixels_per_point();
            let rect = ui.available_rect_before_wrap();
            let size = [rect.width(), rect.height()].map(|v| (v * ppp).floor() as u32);
            if size.contains(&0) {
                self.viewport.suspend();
                self.viewport_rect = None;
                self.hud.clear();
                return;
            }
            if !diagnostic {
                let language = self.preferences.language;
                if self.preferences.overlays.centers || self.has_selected_points_for_view() {
                    let mut center_alpha = self.preferences.overlays.centers_alpha;
                    let changed = egui::Area::new(egui::Id::new("studio.center-opacity"))
                        .order(egui::Order::Foreground)
                        .fixed_pos(rect.left_top() + egui::vec2(12., 12.))
                        .show(ui.ctx(), |ui| {
                            ui.add(egui::Slider::new(&mut center_alpha, 20..=100).text(
                                pensieve_ui::i18n::text("overlay.opacity", language).unwrap(),
                            ))
                            .changed()
                        })
                        .inner;
                    if changed {
                        self.update_overlays(pensieve_ui::hud::Overlays {
                            centers_alpha: center_alpha,
                            ..self.preferences.overlays
                        });
                    }
                }
            }
            let nodes = self
                .viewer
                .rows()
                .into_iter()
                .filter_map(|row| {
                    (row.effective && matches!(row.node.kind, NodeKind::Instance(_)))
                        .then_some(row.id)
                })
                .collect::<Vec<_>>();
            let local_tool = editing.is_some_and(|_| {
                let tool = &self.selections[&node];
                !(tool.uses_scene_click()
                    || (tool.uses_scene_area()
                        && self.input.as_ref().is_some_and(|dispatch| {
                            dispatch.projection() == pensieve_viewport::ProjectionMode::Orthographic
                        })))
                    && self.viewport_drag.is_none()
                    && self.modifier_preview.is_none()
            });
            let origin = egui::pos2(
                (rect.left() * ppp).round() / ppp,
                (rect.top() * ppp).round() / ppp,
            );
            let rect =
                egui::Rect::from_min_size(origin, egui::vec2(size[0] as f32, size[1] as f32) / ppp);
            if !local_tool {
                self.viewport_rect = Some(rect);
                self.process_viewport_pointer_events(ui.ctx());
            }
            let request_result = if local_tool {
                Ok(self.viewer.request(size))
            } else {
                self.refresh_evaluated_instances(nodes.iter().copied())
                    .and_then(|()| {
                        self.apply_active_preview_instances();
                        self.viewer
                            .scene_request_with_evaluated_map_strict(
                                size,
                                &self.evaluated_instances,
                            )
                            .map_err(|error| error.to_string())
                    })
            };
            let request = match request_result {
                Ok(Some(request)) => request,
                Ok(None) => {
                    self.suspend_selection();
                    self.controls.cancel();
                    if let Some(dispatch) = &mut self.input {
                        dispatch.suspend();
                    }
                    self.viewport.suspend();
                    self.viewport_rect = None;
                    self.hud.clear();
                    return;
                }
                Err(error) => {
                    self.notice = Some(error);
                    self.suspend_selection();
                    self.controls.cancel();
                    if let Some(dispatch) = &mut self.input {
                        dispatch.suspend();
                    }
                    self.viewport.suspend();
                    self.viewport_rect = None;
                    self.hud.clear();
                    return;
                }
            };
            if local_tool {
                self.viewport_rect = Some(rect);
                self.process_viewport_pointer_events(ui.ctx());
            }
            if !diagnostic {
                self.position_loading_card(ui.ctx(), rect);
            }
            // Switching between a composite view and a local selection tool
            // must not silently change the camera owner to the first instance.
            let navigation_asset = if diagnostic {
                request
                    .asset()
                    .or_else(|| request.instances()?.first().map(|i| i.asset))
            } else {
                self.viewer.target(node).ok().map(|t| t.expected.asset)
            };
            let request = if let Some(_asset) = navigation_asset {
                self.active = Some(node);
                let live_navigation = if let Some(dispatch) = &mut self.input {
                    if self.export.is_some() || (self.shell.covered() && !diagnostic) {
                        dispatch.suspend();
                        dispatch.camera()
                    } else {
                        dispatch.set_language(self.preferences.language);
                        dispatch.viewport(ui.ctx(), rect)
                    }
                } else if editing.is_some() {
                    self.controls.update_selecting(ui.ctx(), rect)
                } else {
                    self.controls.update(ui.ctx(), rect)
                };
                let navigation = if diagnostic {
                    live_navigation
                } else {
                    self.apply_hud_actions(live_navigation)
                };
                let request = request.with_navigation(navigation);
                if let Some(dispatch) = &self.input {
                    request.with_projection(dispatch.projection())
                } else {
                    request
                }
            } else {
                self.controls.cancel();
                if let Some(dispatch) = &mut self.input {
                    dispatch.suspend();
                }
                self.viewport_rect = None;
                self.hud.clear();
                request
            };
            // ClickViewport owns the selected-point overlay while an inline
            // selection tool is active.  Suppress the viewer's selected
            // center flag in that path so the same point is not composited
            // twice in the Metal frame.  Clean and scene views keep the
            // stable-ID selection in ModelRequest for warm-gold markers.
            let request = if editing.is_none() {
                self.selected_ids_for_view()
                    .into_iter()
                    .fold(request, |request, (node, ids)| {
                        request.with_selected_ids(node, ids)
                    })
            } else {
                request
            };
            let request = self
                .selections
                .iter()
                .filter(|(_, selection)| selection.isolated())
                .fold(request, |request, (node, selection)| {
                    request.with_isolated_ids(*node, selection.selected_ids(*node))
                });
            let request = request
                .with_center_overlay(
                    self.preferences.overlays.centers,
                    self.preferences.overlays.centers_opacity(),
                )
                .with_crop_overlay(self.shell.is_edit_mode() && self.crop_wireframe);
            let presented_instances = request
                .instances()
                .map(|instances| {
                    instances
                        .iter()
                        .map(|instance| (instance.node, instance.asset))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| {
                    request
                        .asset()
                        .map(|asset| vec![(node, asset)])
                        .unwrap_or_default()
                });
            if presented_instances.is_empty() {
                self.presented.reset();
                self.presented_scene = None;
            } else if self.presented_scene.as_ref() != Some(&presented_instances) {
                self.presented.reset();
                self.presented_scene = Some(presented_instances.clone());
            }
            let sample = if let Some(_asset) = editing {
                self.viewport.suspend();
                self.selections.get_mut(&node).unwrap().show(
                    ui,
                    self.viewer.gpu(),
                    &self.brush,
                    node,
                    request.clone(),
                    rect,
                )
            } else {
                self.viewport
                    .update(&self.viewer, &self.brush, request.clone())
            };
            if editing.is_some() {
                self.apply_pending_selection_restore(node);
            }
            if editing.is_some()
                && !self.pending_selection_restore.contains(&node)
                && let Some(selection) = self.selections.get(&node)
            {
                self.sync_editor_selection(node, selection.selected_ids(node));
            }
            let (frame, displayed) = match sample {
                Ok(Some(sample)) => {
                    if sample.1 != request {
                        ui.ctx().request_repaint();
                    }
                    sample
                }
                Ok(None) => {
                    ui.ctx().request_repaint();
                    return;
                }
                Err(e) => {
                    self.notice = Some(format!(
                        "Viewport budget fallback: keeping the last valid frame at its previous resolution ({e})"
                    ));
                    if let Some(sample) = self.viewport.fallback(&request) {
                        sample
                    } else {
                        ui.label(e.to_string());
                        return;
                    }
                }
            };
            #[cfg(test)]
            {
                self.sampled_request = Some(displayed.clone());
                self.sampled = Some((rect, frame.id(), frame.generation(), frame.slot()));
            }
            let mut points = 0_u64;
            let mut degrees = Vec::with_capacity(presented_instances.len());
            let mut selected = 0_u64;
            for (node, asset) in &presented_instances {
                if let Some(host) = self.assets.get(*asset) {
                    let parameters = host.points().parameters();
                    points = points.saturating_add(parameters.len() as u64);
                    degrees.push(parameters.sh_count().isqrt().saturating_sub(1) as u32);
                }
                if let Some(selection) = self.selections.get(node) {
                    selected = selected.saturating_add(selection.selection().total_count() as u64);
                }
            }
            let model = telemetry::PresentedTelemetry {
                points,
                sh_degree: telemetry::PresentedTelemetry::mixed_sh(degrees),
                selection: selected,
                ..Default::default()
            };
            let at = Duration::from_secs_f64(ui.input(|input| input.time.max(0.0)));
            self.presented.record(Some(frame.id()), at, model);
            let image = pensieve_ui::native_viewport(&frame, current);
            let painter = ui.painter().with_clip_rect(rect);
            let overlays = self.preferences.overlays;
            if diagnostic {
                painter.rect_filled(rect, 0., egui::Color32::BLACK);
            } else {
                overlays.backdrop.paint(&painter, rect, 16.);
            }
            painter.image(
                image,
                rect,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                egui::Color32::WHITE,
            );
            let bounds = if diagnostic {
                Default::default()
            } else {
                self.focus_bounds(None)
            };
            if overlays.grid || overlays.axes || self.shell.is_edit_mode() {
                let frustum = if editing.is_some() {
                    // Selection owns its own frame queue. Reconstruct from the
                    // displayed navigation, never from a pending gesture.
                    let (min, max) = bounds.1.unwrap_or_default();
                    displayed
                        .camera(min.into(), max.into())
                        .ok()
                        .map(pensieve_viewport::Frustum)
                } else {
                    self.viewport.sampled_camera
                };
                if let Some(view) = frustum {
                    use egui::Color32;
                    let colors = [
                        Color32::from_white_alpha(55),
                        Color32::from_rgb(210, 65, 65),
                        Color32::from_rgb(75, 190, 105),
                        Color32::from_rgb(80, 135, 230),
                    ];
                    for (i, batch) in view
                        .guide_lines(displayed.projection(), overlays.grid, overlays.axes)
                        .into_iter()
                        .enumerate()
                    {
                        for edge in batch {
                            painter.line_segment(
                                edge.map(|[x, y]| {
                                    rect.center() + rect.size() * egui::vec2(x, -y) * 0.5
                                }),
                                (if i == 0 { 0.75 } else { 1.4 }, colors[i]),
                            );
                        }
                    }
                }
            }
            self.paint_gizmo_overlay(&painter, rect, &displayed, bounds.1);
            self.paint_crop_handles(&painter, rect, &displayed, bounds.1);
            let inspect = inspect_mode;
            let clean = self.input.as_ref().is_some_and(|dispatch| {
                matches!(dispatch.context.mode, pensieve_ui::commands::Mode::Clean)
            });
            if !diagnostic {
                let sample = self.presented.snapshot();
                self.hud.show_telemetry(
                    &painter,
                    rect,
                    pensieve_ui::hud::FrameHudState {
                        fps: sample.fps,
                        frame_ms: sample.frame_ms,
                        points: sample.points,
                        sh_degree: sample.sh_degree,
                        selected: sample.selection,
                    },
                );
            }
            if diagnostic {
                // The legacy diagnostic inspector is the pixel oracle for
                // the viewport and samples the full image rect. Keep its
                // reference pixels free of Studio HUD overlays. The scoped
                // Studio workspace below remains the production HUD path.
                self.hud.clear();
            } else {
                let (fly, projection) = self.input.as_ref().map_or(
                    (false, pensieve_viewport::ProjectionMode::Perspective),
                    |dispatch| (dispatch.flying(), dispatch.projection()),
                );
                self.hud.show_with_projection(
                    &painter,
                    rect,
                    displayed.navigation(),
                    self.viewer.preview().is_some(),
                    bounds.0.is_some(),
                    self.loading_card,
                    inspect,
                    clean,
                    self.preferences.language,
                    fly,
                    projection,
                    playing,
                );
            }
            (rect, image, Some(frame))
        } else {
            let busy = self
                .load
                .as_ref()
                .is_some_and(|load| load.progress().result.is_none());
            self.viewport.suspend();
            self.controls.cancel();
            if !busy && let Some(dispatch) = &mut self.input {
                dispatch.suspend();
            }
            self.active = None;
            self.viewport_rect = None;
            self.hud.clear();
            let canvas_rect = ui.available_rect_before_wrap();
            if !diagnostic {
                self.position_loading_card(ui.ctx(), canvas_rect);
            }
            if busy {
                ui.label(
                    pensieve_ui::i18n::text("state.loading", self.preferences.language)
                        .unwrap_or("Loading…"),
                );
                ui.ctx().request_repaint_after(Duration::from_millis(16));
            } else if self.document.mounted.as_ref().is_some_and(|m| m.external) {
                ui.centered_and_justified(|ui| ui.label(self.tr("project.loaded")));
            } else {
                let preview = self.drop_preview.as_ref().map(|p| p.message());
                let recent = self
                    .preferences
                    .recent_projects
                    .iter()
                    .map(|entry| {
                        (
                            entry.path.clone(),
                            entry.path.exists()
                                && classify_drop(&entry.path) == DropTarget::Project,
                        )
                    })
                    .collect::<Vec<_>>();
                let action = if diagnostic {
                    pensieve_ui::welcome::show(ui, preview.as_deref(), self.drop_preview.is_some())
                } else {
                    pensieve_ui::chrome::welcome_with_recent(
                        ui,
                        self.preferences.language,
                        preview.as_deref(),
                        &recent,
                    )
                };
                if let Some(action) = action {
                    self.welcome_action = Some(action);
                }
            }
            // Keep one completion callback for the empty scene so the
            // existing renderer identity probe still exercises the production
            // callback path. The welcome canvas itself contains no 60x100
            // placeholder image.
            // Keep the legacy 60x100 probe contract for the registered native
            // texture. The visible empty state is the welcome canvas above.
            let rect = if diagnostic {
                let rect = egui::Rect::from_min_size(canvas_rect.min, egui::vec2(60., 100.));
                ui.painter().image(
                    self.image,
                    rect,
                    egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                    egui::Color32::WHITE,
                );
                rect
            } else {
                canvas_rect
            };
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                Completion {
                    owner: self.owner.clone(),
                    completed: self.completed.clone(),
                    image: self.image,
                    lease: None,
                },
            ));
            return;
        };
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            Completion {
                owner: self.owner.clone(),
                completed: self.completed.clone(),
                image,
                lease: lease.map(|frame| frame as Arc<dyn Send + Sync>),
            },
        ));
    }

    #[cfg(test)]
    #[allow(dead_code)] // Only the standalone Native transaction fixture sets a save point.
    pub(crate) fn mark_scene_saved(&mut self) {
        self.document.saved = Some(self.viewer_scene());
    }

    #[cfg(test)]
    pub(crate) fn scene_draft(&self) -> Option<&str> {
        self.shell.rename.as_ref().map(|(_, name)| name.as_str())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_modifier_value(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
        modifier: pensieve_scene::modifiers::ModifierId,
    ) -> Option<pensieve_scene::modifiers::Modifier> {
        self.editor_document
            .as_ref()?
            .document
            .live()
            .editor(node.0)
            .ok()?
            .modifiers
            .nodes()
            .iter()
            .find(|entry| entry.id == modifier)
            .map(|entry| entry.modifier.clone())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_editor_history_cursor(&self) -> Option<usize> {
        self.editor_document
            .as_ref()
            .map(|document| document.document.history().cursor)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_editor_undo(&mut self) -> Result<bool, String> {
        let changed = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?
            .document
            .undo()
            .map_err(str::to_owned)?;
        if changed {
            let nodes = self
                .viewer
                .rows()
                .into_iter()
                .filter_map(|row| {
                    (row.effective
                        && matches!(
                            row.node.kind,
                            pensieve_application::viewer::NodeKind::Instance(_)
                        ))
                    .then_some(row.id)
                })
                .collect::<Vec<_>>();
            self.refresh_evaluated_instances(nodes)?;
        }
        Ok(changed)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_editor_redo(&mut self) -> Result<bool, String> {
        let changed = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?
            .document
            .redo()
            .map_err(str::to_owned)?;
        if changed {
            let nodes = self
                .viewer
                .rows()
                .into_iter()
                .filter_map(|row| {
                    (row.effective
                        && matches!(
                            row.node.kind,
                            pensieve_application::viewer::NodeKind::Instance(_)
                        ))
                    .then_some(row.id)
                })
                .collect::<Vec<_>>();
            self.refresh_evaluated_instances(nodes)?;
        }
        Ok(changed)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_prepare_pointer_fixture(
        &mut self,
        node: pensieve_application::viewer::SceneNodeId,
    ) -> Result<(), String> {
        if self.editor_document.is_none() {
            self.editor_document = Some(StudioDocument::from_viewer(self)?);
        }
        let document = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?;
        let target = document.document.target(node.0).map_err(str::to_owned)?;
        let existing = document
            .document
            .live()
            .editor(node.0)
            .map_err(str::to_owned)?
            .modifiers
            .nodes()
            .iter()
            .map(|entry| entry.id.0)
            .collect::<std::collections::BTreeSet<_>>();
        let next_id = |existing: &std::collections::BTreeSet<u64>| {
            (1..=u64::MAX).find(|id| !existing.contains(id))
        };
        let transform_id = next_id(&existing).ok_or("modifier id exhausted")?;
        if !document
            .document
            .live()
            .editor(node.0)
            .map_err(str::to_owned)?
            .modifiers
            .nodes()
            .iter()
            .any(|entry| {
                matches!(
                    entry.modifier,
                    pensieve_scene::modifiers::Modifier::Transform(_)
                )
            })
        {
            document
                .document
                .modify(pensieve_editor::ModifierAdjustment::Add {
                    target,
                    node: pensieve_editor::ModifierNode::new(
                        pensieve_scene::modifiers::ModifierId(transform_id),
                        pensieve_scene::modifiers::Modifier::Transform(
                            pensieve_scene::modifiers::Transform::default(),
                        ),
                    ),
                    merge_key: None,
                })
                .map_err(str::to_owned)?;
        }
        let existing = document
            .document
            .live()
            .editor(node.0)
            .map_err(str::to_owned)?
            .modifiers
            .nodes()
            .iter()
            .map(|entry| entry.id.0)
            .collect::<std::collections::BTreeSet<_>>();
        let crop_id = next_id(&existing).ok_or("modifier id exhausted")?;
        if !document
            .document
            .live()
            .editor(node.0)
            .map_err(str::to_owned)?
            .modifiers
            .nodes()
            .iter()
            .any(|entry| matches!(entry.modifier, pensieve_scene::modifiers::Modifier::Crop(_)))
        {
            let crop = pensieve_scene::modifiers::CropVolume::boxed(
                pensieve_scene::modifiers::Transform::default(),
                [0.75, 0.75, 0.75],
                pensieve_scene::modifiers::CropKeep::KeepInside,
            )
            .map_err(|error| error.to_string())?;
            document
                .document
                .modify(pensieve_editor::ModifierAdjustment::Add {
                    target,
                    node: pensieve_editor::ModifierNode::new(
                        pensieve_scene::modifiers::ModifierId(crop_id),
                        pensieve_scene::modifiers::Modifier::Crop(crop),
                    ),
                    merge_key: None,
                })
                .map_err(str::to_owned)?;
        }
        document.refresh_history_bytes();
        self.shell.set_mode(pensieve_ui::commands::Mode::Edit);
        self.open_editor();
        self.refresh_evaluated_instances([node])
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_pointer_handles(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
    ) -> Option<(egui::Pos2, egui::Pos2)> {
        let state = self
            .editor_document
            .as_ref()?
            .document
            .live()
            .editor(node.0)
            .ok()?;
        let transform = state
            .modifiers
            .nodes()
            .iter()
            .find_map(|entry| match entry.modifier {
                pensieve_scene::modifiers::Modifier::Transform(value) => Some(value),
                _ => None,
            })?;
        let crop = state
            .modifiers
            .nodes()
            .iter()
            .find_map(|entry| match entry.modifier {
                pensieve_scene::modifiers::Modifier::Crop(value) => Some(value),
                _ => None,
            })?;
        let origin = pensieve_scene::DVec3::from_array(transform.translation.map(f64::from));
        let x = self.viewport_screen_point(origin + pensieve_scene::DVec3::X)?;
        let face = pensieve_viewport::crop::CropGeometry::handles(crop)
            .ok()?
            .into_iter()
            .find(|point| {
                point.handle == pensieve_viewport::crop::CropHandle::Face { axis: 0, side: 1 }
            })?;
        let face = self.viewport_screen_point(pensieve_scene::DVec3::from_array(face.position))?;
        Some((x, face))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_pointer_hit(&self, position: egui::Pos2) -> bool {
        self.pointer_hit(position).is_some()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_viewport_drag_active(&self) -> bool {
        self.viewport_drag.is_some()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_preview_modifier_value(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
        modifier: pensieve_scene::modifiers::ModifierId,
    ) -> Option<pensieve_scene::modifiers::Modifier> {
        match self.viewport_drag.as_ref()? {
            ViewportDrag::Gizmo {
                node: current_node,
                modifier: current_modifier,
                current,
                ..
            }
            | ViewportDrag::Crop {
                node: current_node,
                modifier: current_modifier,
                current,
                ..
            } if *current_node == node && *current_modifier == modifier => Some(current.clone()),
            _ => None,
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_sampled_evaluated_snapshot(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
    ) -> Option<(u64, Vec<f32>)> {
        let request = self.sampled_request.as_ref()?;
        let scene = request
            .evaluated()
            .map(std::sync::Arc::as_ref)
            .filter(|_| self.viewer.preview() == Some(node))
            .or_else(|| {
                request
                    .instances()?
                    .iter()
                    .find(|instance| instance.node == node)
                    .and_then(|instance| instance.evaluated.as_deref())
            })?;
        Some((
            scene.stack_version(),
            scene.parameters().transforms().to_vec(),
        ))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_sampled_has_evaluated(&self) -> bool {
        self.sampled_request.as_ref().is_some_and(|request| {
            request.evaluated().is_some()
                || request.instances().is_some_and(|instances| {
                    instances
                        .iter()
                        .any(|instance| instance.evaluated.is_some())
                })
        })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_sampled_evaluation_counts(&self) -> (bool, usize, usize) {
        self.sampled_request
            .as_ref()
            .map_or((false, 0, 0), |request| {
                let instances = request.instances().unwrap_or_default();
                (
                    request.evaluated().is_some(),
                    instances.len(),
                    instances
                        .iter()
                        .filter(|instance| instance.evaluated.is_some())
                        .count(),
                )
            })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_navigation(&self) -> Option<pensieve_viewport::Navigation> {
        self.input.as_ref().map(|dispatch| dispatch.camera())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_set_crop_wireframe(&mut self, enabled: bool) {
        self.crop_wireframe = enabled;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_ledgers(&self) -> (u64, u64, u64, u64) {
        let host = self.assets.cpu_ledger().snapshot();
        let gpu = self.viewer.gpu().ledger().snapshot();
        (host.active, host.reserved, gpu.active, gpu.reserved)
    }

    fn has_transform_modifier(&self) -> bool {
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            return false;
        };
        self.editor_document
            .as_ref()
            .and_then(|document| document.document.live().editor(node.0).ok())
            .is_some_and(|state| {
                state.modifiers.nodes().iter().any(|entry| {
                    matches!(
                        entry.modifier,
                        pensieve_scene::modifiers::Modifier::Transform(_)
                    )
                })
            })
    }

    fn has_crop_modifier(&self) -> bool {
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            return false;
        };
        self.editor_document
            .as_ref()
            .and_then(|document| document.document.live().editor(node.0).ok())
            .is_some_and(|state| {
                state.modifiers.nodes().iter().any(|entry| {
                    matches!(entry.modifier, pensieve_scene::modifiers::Modifier::Crop(_))
                })
            })
    }

    fn base_scene_read_only(&self) -> bool {
        self.document.mounted.as_ref().is_some_and(|m| m.reader)
            || self.viewer.training_unlocked()
            || self
                .project
                .as_ref()
                .and_then(|project| project.report())
                .is_some_and(|report| report.read_only())
    }

    fn scene_read_only(&self) -> bool {
        let explicit = self.input.as_ref().and_then(|dispatch| {
            (dispatch.context.read_only != self.last_dispatched_read_only)
                .then_some(dispatch.context.read_only)
        });
        self.base_scene_read_only() || explicit.unwrap_or(self.read_only_override)
    }

    fn scene_error(&mut self, error: scene_bridge::SceneBridgeError) {
        match error {
            scene_bridge::SceneBridgeError::InvalidTransform
            | scene_bridge::SceneBridgeError::SingularTransform(_)
            | scene_bridge::SceneBridgeError::TransformTarget(_) => {
                self.error = Some(self.tr("scene.transform_invalid").into());
            }
            scene_bridge::SceneBridgeError::Gpu(error) => self.notice = Some(error.to_string()),
            scene_bridge::SceneBridgeError::InjectedFailure => {
                self.notice = Some("scene transaction publish was rejected".into())
            }
            scene_bridge::SceneBridgeError::NoOp => (),
            _ => self.error = Some(error.to_string()),
        }
    }

    fn focus_scene_node(&mut self, id: Option<pensieve_application::viewer::SceneNodeId>) {
        let (target, scene) = self.focus_bounds(id);
        let Some(target) = target else {
            return;
        };
        if let Some(dispatch) = &mut self.input {
            let current = dispatch.camera();
            dispatch.set_camera(current.focused_arrays(Some(target), scene));
        }
    }

    fn apply_scene_actions(
        &mut self,
        ui: &egui::Ui,
        mut actions: Vec<pensieve_ui::scene::SceneAction>,
    ) {
        let tree_interacted = pensieve_ui::scene::take_tree_interaction(ui.ctx());
        use pensieve_ui::scene::{MenuAction, SceneAction, menu_enabled, merge_available};
        // The tree also reads raw Enter/F2 and drag releases. A modal blocks
        // widget clicks, but those raw events still reach the background UI.
        if self.export.is_some() || self.overwrite.is_some() {
            return;
        }
        if tree_interacted && let Some(dispatch) = &mut self.input {
            dispatch.context.focus = pensieve_ui::commands::Focus::Tree;
        }
        let read_only = self.scene_read_only();
        self.scene_bridge.set_read_only(read_only);
        let had_redo = self.scene_bridge.redo_len() > 0;
        // The scene button spans the row. Only its painted name starts editing.
        // Keep keyboard and context-menu rename independent of pointer position.
        if let [
            SceneAction::Select { id, .. },
            SceneAction::Menu(MenuAction::Rename),
            ..,
        ] = actions.as_slice()
            && ui.input(|i| {
                i.pointer
                    .button_double_clicked(egui::PointerButton::Primary)
            })
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
            && !Self::scene_name_at(ui, *id, pos)
        {
            actions[1] = SceneAction::Focus(*id);
        }
        for action in actions {
            match action {
                SceneAction::Select { .. } | SceneAction::Clear => {
                    let order = if matches!(action, SceneAction::Select { modifiers, .. } if modifiers.shift)
                    {
                        self.shell.scene_order(
                            &self.viewer,
                            self.input.is_none() || self.shell.diagnostic,
                        )
                    } else {
                        Vec::new()
                    };
                    self.targets.apply(&mut self.viewer, action, &order);
                }
                SceneAction::Focus(id) => self.focus_scene_node(Some(id)),
                SceneAction::ToggleVisibility(id, visible) => {
                    if let Err(error) = self.viewer.set_view_visibility(id, visible) {
                        self.error = Some(error.to_string());
                    }
                }
                SceneAction::ToggleSolo(id) => {
                    if let Err(error) = self.viewer.toggle_solo(id) {
                        self.error = Some(error.to_string());
                    }
                }
                SceneAction::ToggleFold(id) => self.shell.toggle_fold(id),
                SceneAction::Reparent { id, parent, index } => {
                    if let Err(error) =
                        self.scene_bridge
                            .reparent(&mut self.viewer, id, parent, index)
                    {
                        self.scene_error(error);
                    } else {
                        self.note_history_operation(HistoryKind::Scene);
                        self.targets.adopt_viewer_selection(&self.viewer);
                    }
                }
                SceneAction::RenameCommit { id, name } => {
                    match self.scene_bridge.rename(&mut self.viewer, id, name) {
                        Ok(()) => {
                            self.note_history_operation(HistoryKind::Scene);
                            self.shell.cancel_rename();
                            self.targets.adopt_viewer_selection(&self.viewer);
                        }
                        Err(scene_bridge::SceneBridgeError::NoOp) => self.shell.cancel_rename(),
                        Err(scene_bridge::SceneBridgeError::InvalidName) => {
                            self.notice = Some(self.tr("scene.rename_invalid").to_owned());
                        }
                        Err(error) => {
                            // A rejected draft must not submit again on the next lost-focus frame.
                            self.shell.cancel_rename();
                            if matches!(error, scene_bridge::SceneBridgeError::ProtectedNode(_)) {
                                self.notice = Some(self.tr("scene.rename_protected").to_owned());
                            } else {
                                self.scene_error(error);
                            }
                        }
                    }
                }
                SceneAction::RenameCancel(_) => self.shell.cancel_rename(),
                SceneAction::Menu(menu) => {
                    if menu == MenuAction::ExportSelected && self.export_active() {
                        self.notice = Some(self.tr("export.busy_hint").into());
                        continue;
                    }
                    if !menu_enabled(
                        menu,
                        read_only,
                        merge_available(&self.viewer, self.targets.selected()),
                    ) {
                        continue;
                    }
                    if menu == MenuAction::Delete {
                        let ids = self.targets.selected().iter().copied().collect::<Vec<_>>();
                        if let Err(error) = self.scene_bridge.delete_many(&mut self.viewer, ids) {
                            self.scene_error(error);
                        } else {
                            self.note_history_operation(HistoryKind::Scene);
                            if self.viewer.selected().is_some() {
                                self.targets.adopt_viewer_selection(&self.viewer);
                            } else {
                                self.targets = Default::default();
                            }
                        }
                        continue;
                    }
                    match self
                        .targets
                        .dispatch_menu(&mut self.viewer, menu, read_only)
                    {
                        Err(error) => self.error = Some(error),
                        Ok(None) => (),
                        Ok(Some(menu)) => match menu {
                            MenuAction::Focus => {
                                self.focus_scene_node(None);
                            }
                            MenuAction::NewGroup => {
                                match self.scene_bridge.new_group(&mut self.viewer) {
                                    Ok(id) => {
                                        self.note_history_operation(HistoryKind::Scene);
                                        self.targets.adopt_viewer_selection(&self.viewer);
                                        let node = &self.viewer.project().unwrap().nodes()[&id];
                                        self.shell.reveal_group(node.parent);
                                        self.shell.begin_rename(id, node.name.clone());
                                    }
                                    Err(error) => self.scene_error(error),
                                }
                            }
                            MenuAction::ExportSelected => {
                                self.open_export(pensieve_ui::export::Scope::Selected)
                            }
                            MenuAction::ImportModel => {
                                self.welcome_action = Some(pensieve_ui::WelcomeAction::OpenFile)
                            }
                            MenuAction::ExpandAll => self.shell.expand_all(),
                            MenuAction::CollapseAll => self.shell.collapse_all(&self.viewer),
                            MenuAction::Rename => {
                                let Some(id) = self.targets.selected().iter().next().copied()
                                else {
                                    continue;
                                };
                                if matches!(
                                    id,
                                    pensieve_application::viewer::SCENE_ROOT
                                        | pensieve_application::viewer::IMPORTS_ROOT
                                ) {
                                    self.notice =
                                        Some(self.tr("scene.rename_protected").to_owned());
                                    continue;
                                }
                                let name = self
                                    .viewer
                                    .rows()
                                    .into_iter()
                                    .find(|row| row.id == id)
                                    .map(|row| row.name.to_owned())
                                    .unwrap_or_default();
                                self.shell.begin_rename(id, name);
                            }
                            MenuAction::Duplicate => {
                                self.notice = Some(
                                    pensieve_ui::i18n::text(
                                        "scene.action_unavailable",
                                        self.preferences.language,
                                    )
                                    .unwrap()
                                    .into(),
                                );
                            }
                            MenuAction::MergeSelected => {
                                if let Err(error) = self.merge_selected() {
                                    self.error = Some(error);
                                }
                            }
                            MenuAction::Delete => unreachable!("delete handled above"),
                        },
                    }
                }
            }
        }
        if had_redo
            && self.scene_bridge.redo_len() == 0
            && let Err(error) = self.viewer.collect()
        {
            self.error = Some(error.to_string());
        }
        if self.input.is_some() {
            self.sync_shell();
        }
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        if let Some(job) = self.document.saving.take() {
            let _ = job.join();
        }
        self.photos = None;
        self.training = None;
        self.work_panel = None;
        if let Some(load) = self.load.take() {
            load.cancel();
        }
        if let Err(err) = self.owner.wait(None) {
            eprintln!("egui drain failed: {err}");
        }
        self.renderer.write().free_texture(&self.image);
        eprintln!(
            "egui unregister image={:?} completed={} size={:?}",
            self.image,
            self.completed(),
            self.preview.view().texture().size()
        );
    }
}

// The capability is installed by the app creator, never by a callback.
// The native Painter owns its RenderState for the lifetime of this renderer.
// Its fields are private, and neither the renderer nor this startup job can
// be supplied by callers of run(). Addresses are never dereferenced or used
// to certify a new binding. Moving a field fails closed.
struct RendererOwner(Handles);

fn verify_renderer(owner: &Handles, resources: &egui_wgpu::CallbackResources) {
    let renderer = resources.get::<RendererOwner>().expect("unbound renderer");
    owner.verify(&renderer.0).expect("foreign renderer");
}

struct PainterSlots(usize, usize);
struct PinPainter(Handles);

impl egui_wgpu::CallbackTrait for PinPainter {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &egui_wgpu::ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        verify_renderer(&self.0, resources);
        if let Some(slots) = resources.get::<PainterSlots>() {
            assert_eq!(
                (slots.0, slots.1),
                (
                    std::ptr::from_ref(device).addr(),
                    std::ptr::from_ref(queue).addr()
                )
            );
            return Vec::new();
        }
        resources.insert(PainterSlots(
            std::ptr::from_ref(device).addr(),
            std::ptr::from_ref(queue).addr(),
        ));
        self.0.record("eframe painter bound");
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        _: &mut wgpu::RenderPass<'static>,
        _: &egui_wgpu::CallbackResources,
    ) {
    }
}

struct Completion {
    lease: Option<Arc<dyn Send + Sync>>,
    owner: Handles,
    completed: Arc<AtomicUsize>,
    image: egui::TextureId,
}

impl egui_wgpu::CallbackTrait for Completion {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &egui_wgpu::ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        verify_renderer(&self.owner, resources);
        // Accept a complete native Painter borrow or a complete borrow of the
        // sealed allocation (direct rendering). Never combine the two.
        let native = resources.get::<PainterSlots>().is_some_and(|slots| {
            slots.0 == std::ptr::from_ref(device).addr()
                && slots.1 == std::ptr::from_ref(queue).addr()
        });
        if !native {
            self.owner
                .verify_pair(device, queue)
                .expect("egui GPU changed");
        }
        self.owner.record(if native {
            "egui prepare native"
        } else {
            "egui prepare direct"
        });
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        verify_renderer(&self.owner, resources);
        let completed = self.completed.clone();
        let owner = self.owner.clone();
        let image = self.image;
        let lease = self.lease.clone();
        owner.record(&format!("ui paint image={image:?}"));
        // Deferred action on the actual egui pass. A discarded encoder or a
        // mere queue poll cannot produce this acknowledgement.
        pass.on_submitted_work_done(move || {
            owner.record(&format!("ui complete image={image:?}"));
            drop(lease);
            completed.fetch_add(1, Ordering::Release);
        });
    }
}

type Sample = (Arc<ReadFrame>, ModelRequest);

#[derive(Default)]
struct Viewport {
    frames: DoubleBuffer,
    scheduler: Scheduler<ModelRequest>,
    last: Option<ModelRequest>,
    last_id: Option<u64>,
    id: u64,
    shown: Option<Arc<ReadFrame>>,
    shown_request: Option<ModelRequest>,
    last_camera: Option<pensieve_viewport::Frustum>,
    sampled_camera: Option<pensieve_viewport::Frustum>,
}

impl Viewport {
    fn suspend(&mut self) {
        self.shown = None;
        self.shown_request = None;
        self.last_camera = None;
        self.sampled_camera = None;
        self.last = None;
        self.last_id = None;
        self.scheduler = Scheduler::default();
        self.frames.suspend();
    }

    fn update(
        &mut self,
        viewer: &Viewer,
        brush: &BrushViewer,
        request: ModelRequest,
    ) -> Result<Option<Sample>, Box<dyn std::error::Error + Send + Sync>> {
        let gpu = viewer.gpu();
        gpu.handles().device().poll(wgpu::PollType::Poll)?;
        // The scheduler owns the producer slot. A completion only frees the
        // exact camera sequence that was submitted, so an old callback cannot
        // unlock or overwrite a newer request.
        if let (Some(last_id), Some(pose)) = (self.last_id, self.last.clone())
            && self.frames.ready() == Some(last_id)
        {
            let completed = Work::Render {
                sequence: last_id,
                pose,
            };
            self.scheduler.complete(&completed, true);
        }
        if let Some(last_id) = self.last_id
            && self.last.is_some()
            && self.shown.is_none()
        {
            let Some(frame) = self.frames.take(Some(last_id)) else {
                return Ok(None);
            };
            self.shown_request = self.last.clone();
            self.sampled_camera = self.last_camera;
            self.shown = Some(Arc::new(frame));
        }
        let queued = self
            .scheduler
            .pending_camera()
            .is_some_and(|(_, pose)| *pose == request);
        if self.last != Some(request.clone()) && !queued {
            let id = self.id.checked_add(1).ok_or("frame overflow")?;
            self.scheduler.request_camera(id, request.clone());
        }
        if let Some(Work::Render { sequence, pose }) = self.scheduler.dispatch_boundary() {
            let work = Work::Render {
                sequence,
                pose: pose.clone(),
            };
            // Pair the actual Brush camera with the same sequence as the
            // texture. No second scene traversal or GPU readback for guides.
            let rendered = if pose.instances().is_some() || pose.asset().is_some() {
                brush
                    .render_selection(gpu, &mut self.frames, sequence, pose.clone())
                    .map(|c| Some(pensieve_viewport::Frustum(c)))
            } else {
                brush
                    .render(gpu, &mut self.frames, sequence, pose.clone())
                    .map(|_| None)
            };
            self.last_camera = match rendered {
                Ok(camera) => camera,
                Err(error) => {
                    self.scheduler.complete(&work, false);
                    self.id = sequence;
                    return Err(error);
                }
            };
            let previous =
                self.shown
                    .take()
                    .zip(self.shown_request.take())
                    .filter(|(_, previous)| {
                        *previous == request
                            || (!previous.uses_authored_camera()
                                && previous.clone().with_navigation(request.navigation())
                                    == request)
                    });
            self.last = Some(pose);
            self.last_id = Some(sequence);
            self.id = sequence;
            // During a continuous gesture show the last completed camera
            // while producing its successor. Never cross a scene/size change.
            return Ok(previous);
        }
        Ok(self
            .shown
            .clone()
            .zip(self.shown_request.clone())
            .filter(|(_, shown_request)| *shown_request == request))
    }

    fn fallback(&self, _request: &ModelRequest) -> Option<Sample> {
        self.shown.clone().zip(self.shown_request.clone())
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::path::Path;

    #[test]
    fn modal_or_blocking_state_suppresses_drop_delivery() {
        use super::drop_blocked_state;
        assert!(drop_blocked_state([
            true, false, false, false, false, false, false, false
        ]));
        assert!(drop_blocked_state([
            false, true, false, false, false, false, false, false
        ]));
        assert!(drop_blocked_state([
            false, false, false, false, false, false, true, false
        ]));
        assert!(!drop_blocked_state([
            false, false, false, false, false, false, false, false
        ]));
    }

    #[test]
    fn drag_leave_has_no_preview_or_route() {
        use super::preview_hover;
        assert_eq!(preview_hover(Vec::new()), None);
    }

    #[test]
    fn budget_recovery_pointer_events_are_reserved_for_the_card() {
        use super::take_floating_events;
        let rect = eframe::egui::Rect::from_min_size(
            eframe::egui::pos2(100., 100.),
            eframe::egui::vec2(320., 240.),
        );
        let inside = eframe::egui::Event::PointerButton {
            pos: eframe::egui::pos2(160., 160.),
            button: eframe::egui::PointerButton::Primary,
            pressed: true,
            modifiers: eframe::egui::Modifiers::NONE,
        };
        let outside = eframe::egui::Event::PointerButton {
            pos: eframe::egui::pos2(8., 8.),
            button: eframe::egui::PointerButton::Primary,
            pressed: true,
            modifiers: eframe::egui::Modifiers::NONE,
        };
        let mut input = eframe::egui::RawInput {
            events: vec![inside.clone(), outside.clone()],
            ..Default::default()
        };
        let card_events = take_floating_events(&mut input, Some(rect));
        assert_eq!(card_events, vec![inside]);
        assert_eq!(input.events, vec![outside]);
    }

    #[test]
    fn classify_drop_routes_videos_folders_ply_sog_and_rejects_unknown_json() {
        use super::*;
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(classify_drop(dir.path()), DropTarget::TrainingWorkspace);

        for video in [
            "clip.mp4",
            "clip.MP4",
            "clip.mov",
            "clip.MOV",
            "clip.m4v",
            "clip.mkv",
            "clip.webm",
            "clip.avi",
            "clip.AVI",
        ] {
            assert_eq!(
                classify_drop(Path::new(video)),
                DropTarget::TrainingWorkspace,
                "{video}"
            );
        }
        assert_eq!(
            classify_drop(Path::new("job.json")),
            DropTarget::Unsupported
        );
        assert_eq!(
            classify_drop(Path::new("JOB.JSON")),
            DropTarget::Unsupported
        );
        assert_eq!(classify_drop(Path::new("scene.ply")), DropTarget::Ply);
        assert_eq!(classify_drop(Path::new("scene.PLY")), DropTarget::Ply);
        assert_eq!(classify_drop(Path::new("scene.sog")), DropTarget::Sog);
        assert_eq!(classify_drop(Path::new("scene.SOG")), DropTarget::Sog);

        for unknown in ["notes.txt", "README", "image.png", "archive.zip"] {
            assert_eq!(
                classify_drop(Path::new(unknown)),
                DropTarget::Unsupported,
                "{unknown}"
            );
        }
        let msg = unsupported_drop_message(Path::new("/tmp/notes.txt"));
        assert!(msg.contains("notes.txt"));
        assert!(msg.contains(".ply") && msg.contains(".sog") && msg.contains(".mp4"));
    }
}
