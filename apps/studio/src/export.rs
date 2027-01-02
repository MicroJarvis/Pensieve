//! The wizard inspects metadata only. Resolve exactly one published version
//! when confirmed. Training results already carry their own version.
use super::{NodeKind, Studio, egui};
use pensieve_application::{
    export::{self, DestinationIdentity, Export, Failure, Source},
    viewer::PointVersion,
};
use pensieve_io::{ply_export, sog::SogVersion};
use pensieve_studio::dialogs::{Dialogs, Native, Outcome, SaveAs};
use pensieve_ui::export::{Draft, Format, Preflight, Scope, Sources, Stats};
use std::{fs, io::ErrorKind, path::Path};

#[derive(Default)]
pub(super) struct ScopeInfo {
    pub sources: Sources,
    scene: Vec<InstanceRef>,
    current: Vec<InstanceRef>,
    selected: Vec<InstanceRef>,
}

#[derive(Clone, Copy)]
struct InstanceRef {
    node: pensieve_application::viewer::SceneNodeId,
    version: PointVersion,
    points: usize,
    sh_count: usize,
}

impl ScopeInfo {
    fn instances(&self, scope: Scope) -> &[InstanceRef] {
        match scope {
            Scope::Scene => &self.scene,
            Scope::Current => &self.current,
            Scope::Selected => &self.selected,
        }
    }
}

impl Studio {
    pub(crate) fn export_sources(&self) -> Sources {
        self.export_scope().sources
    }

    pub(crate) fn export_available(&self) -> bool {
        let sources = self.export_sources();
        sources.scene.points > 0
            || sources
                .modes
                .is_some_and(|modes| modes.scene.preserve.points > 0)
    }

    pub(super) fn export_scope(&self) -> ScopeInfo {
        let mut info = ScopeInfo::default();
        let mut modes = pensieve_ui::export::ModeSources::default();
        let mut selected_group = None;
        let current = self.targets.active();
        // Depth-first rows count each instance once, including two instances
        // of the same asset. Selecting a group and its child never doubles it.
        for row in self.viewer.rows() {
            if selected_group.is_some_and(|depth| row.depth <= depth) {
                selected_group = None;
            }
            let selected = self.targets.selected().contains(&row.id);
            if selected && row.node.kind == NodeKind::Group && selected_group.is_none() {
                selected_group = Some(row.depth);
            }
            let NodeKind::Instance(asset) = row.node.kind else {
                continue;
            };
            let Some(record) = self.viewer.versions().get(&asset) else {
                continue;
            };
            let Ok(host) = self.viewer.resolve(record.version) else {
                continue;
            };
            let params = host.points().parameters();
            let (points, preserve_points) = self
                .evaluated_instances
                .get(&row.id)
                .filter(|scene| scene.source_version() == record.version)
                .map_or((params.len(), params.len()), |scene| {
                    let compact = (0..scene.ids().len())
                        .filter(|&index| {
                            scene.is_visible(index) && !scene.is_logically_deleted(index)
                        })
                        .count();
                    (compact, scene.ids().len())
                });
            let instance = InstanceRef {
                node: row.id,
                version: record.version,
                points,
                sh_count: params.sh_count(),
            };
            if !row.effective {
                continue;
            }
            let include = |stats: &mut Stats| {
                stats.points = stats.points.saturating_add(instance.points);
                stats.sh_count = stats.sh_count.max(instance.sh_count);
            };
            modes.scene.compact.points = modes.scene.compact.points.saturating_add(instance.points);
            modes.scene.compact.sh_count = modes.scene.compact.sh_count.max(instance.sh_count);
            modes.scene.preserve.points =
                modes.scene.preserve.points.saturating_add(preserve_points);
            modes.scene.preserve.sh_count = modes.scene.preserve.sh_count.max(instance.sh_count);
            info.scene.push(instance);
            include(&mut info.sources.scene);
            if current == Some(row.id) {
                include(&mut info.sources.current);
                modes.current.compact.points =
                    modes.current.compact.points.saturating_add(instance.points);
                modes.current.compact.sh_count =
                    modes.current.compact.sh_count.max(instance.sh_count);
                modes.current.preserve.points = modes
                    .current
                    .preserve
                    .points
                    .saturating_add(preserve_points);
                modes.current.preserve.sh_count =
                    modes.current.preserve.sh_count.max(instance.sh_count);
                info.current.push(instance);
            }
            if selected || selected_group.is_some() {
                if row.effective {
                    include(&mut info.sources.selected);
                }
                modes.selected.compact.points = modes
                    .selected
                    .compact
                    .points
                    .saturating_add(instance.points);
                modes.selected.compact.sh_count =
                    modes.selected.compact.sh_count.max(instance.sh_count);
                modes.selected.preserve.points = modes
                    .selected
                    .preserve
                    .points
                    .saturating_add(preserve_points);
                modes.selected.preserve.sh_count =
                    modes.selected.preserve.sh_count.max(instance.sh_count);
                info.selected.push(instance);
            }
        }
        info.sources.modes = Some(modes);
        info
    }

    pub(super) fn direct_export(&mut self, version: PointVersion, ply: bool, ctx: &egui::Context) {
        let draft = Draft {
            path: if ply {
                self.save_as.clone()
            } else {
                self.save_sog_as.clone()
            },
            format: if ply {
                Format::Ply
            } else if self.sog_version == 2 {
                Format::SogV2
            } else {
                Format::SogV3
            },
            axis: "-Y".into(),
            ..Default::default()
        };
        if self.export_active() {
            return;
        }
        let path = Path::new(&draft.path);
        let host = match self.viewer.resolve(version) {
            Ok(host) => host,
            Err(_) => {
                self.notice = Some(self.tr("export.unavailable").into());
                return;
            }
        };
        let target = self.targets.active().or(self.viewer.preview());
        let node = target.and_then(|target| {
            self.viewer.rows().into_iter().find(|row| {
                row.id == target
                    && row.effective
                    && matches!(row.node.kind, NodeKind::Instance(asset) if self
                        .viewer
                        .versions()
                        .get(&asset)
                        .is_some_and(|record| record.version == version))
            })
        });
        let Some(node) = node.map(|row| row.id) else {
            self.notice = Some(self.tr("export.unavailable").into());
            return;
        };
        if self.refresh_evaluated_instances([node]).is_err() {
            self.notice = Some(self.tr("export.unavailable").into());
            return;
        }
        let source_result = match self
            .evaluated_instances
            .get(&node)
            .filter(|scene| scene.source_version() == version)
        {
            Some(scene) => Source::evaluated_with_options(
                &host,
                version,
                scene,
                matches!(
                    draft.output_mode,
                    pensieve_ui::export::OutputMode::PreserveMask
                ),
                matches!(
                    draft.output_mode,
                    pensieve_ui::export::OutputMode::CompactLogicalDeleted
                ),
            ),
            None => Err(Failure::TargetChanged),
        };
        let source = match source_result {
            Ok(source) => source,
            Err(_) => {
                self.notice = Some(self.tr("export.unavailable").into());
                return;
            }
        };
        match DestinationIdentity::capture(path) {
            Ok(DestinationIdentity::Missing) => {
                self.start_export_source(version, draft, source, None, ctx)
            }
            Ok(identity) => {
                self.overwrite = Some(super::PendingExport {
                    version,
                    draft,
                    source,
                    identity,
                });
                ctx.request_repaint();
            }
            Err(Failure::TargetSymlink) => {
                self.notice = Some(self.tr("export.target_symlink").into());
            }
            Err(_) => {
                self.notice = Some(self.tr("export.unavailable").into());
            }
        }
    }

    pub(super) fn capture_export(
        &mut self,
        scope: &ScopeInfo,
        draft: &Draft,
    ) -> Result<(PointVersion, Source), Failure> {
        let instances = scope.instances(draft.scope);
        let first = instances.first().ok_or(Failure::Empty)?;
        self.refresh_evaluated_instances(instances.iter().map(|instance| instance.node))
            .map_err(|_| Failure::Source)?;
        let mut frozen = Vec::with_capacity(instances.len());
        for instance in instances {
            let host = self
                .viewer
                .resolve(instance.version)
                .map_err(|_| Failure::Source)?;
            let state = self
                .viewer
                .project()
                .and_then(|project| project.instance(instance.node).ok())
                .copied()
                .ok_or(Failure::Source)?;
            let world = self
                .viewer
                .world_matrix(instance.node)
                .ok_or(Failure::Source)?;
            let scene = self
                .evaluated_instances
                .get(&instance.node)
                .filter(|scene| scene.source_version() == instance.version)
                .ok_or(Failure::TargetChanged)?;
            let source = Source::evaluated_with_options(
                &host,
                instance.version,
                scene,
                matches!(
                    draft.output_mode,
                    pensieve_ui::export::OutputMode::PreserveMask
                ),
                matches!(
                    draft.output_mode,
                    pensieve_ui::export::OutputMode::CompactLogicalDeleted
                ),
            )?;
            frozen.push(source.instance(world, state.tint, state.opacity));
        }
        Ok((first.version, Source::compose(frozen)?))
    }

    pub(super) fn start_export_source(
        &mut self,
        version: PointVersion,
        draft: Draft,
        source: Source,
        identity: Option<DestinationIdentity>,
        ctx: &egui::Context,
    ) {
        if self.export_active() {
            return;
        }
        let task = self.export_task(source, &draft, identity);
        self.enqueue_export(version, draft, task);
        ctx.request_repaint();
    }

    fn export_task(
        &self,
        source: Source,
        draft: &Draft,
        identity: Option<DestinationIdentity>,
    ) -> Result<Export, Failure> {
        let format = match draft.format {
            Format::Ply => export::Format::Ply(ply_export::PlyExportOptions {
                units_per_meter: draft
                    .units
                    .trim()
                    .parse()
                    .map_err(|_| Failure::Encode("units".into()))?,
                up_axis: match draft.axis.as_str() {
                    "+Y" => ply_export::UpAxis::Y,
                    "-Y" => ply_export::UpAxis::NegY,
                    "+Z" => ply_export::UpAxis::Z,
                    _ => return Err(Failure::Encode("axis".into())),
                },
                ..Default::default()
            }),
            Format::SogV2 => export::Format::Sog(SogVersion::V2),
            Format::SogV3 => export::Format::Sog(SogVersion::V3),
        };
        match identity {
            Some(identity) => {
                Export::start_overwrite(source, format, draft.path.clone().into(), identity)
            }
            None => Export::start(source, format, draft.path.clone().into()),
        }
    }
}

/// Advisory metadata check. Publication must revalidate permissions, identity
/// and overwrite consent. This phase cannot create even a temporary probe.
fn destination(path: &Path) -> Option<&'static str> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let denied = Some("export.not_writable");
    let folder = match fs::metadata(parent) {
        Ok(folder) if folder.is_dir() => folder,
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return denied,
        _ => return Some("export.parent_missing"),
    };
    if folder.permissions().readonly() {
        return denied;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = folder.permissions().mode();
        // Directory creation needs both write and search in a permission class.
        if [0o300, 0o030, 0o003]
            .iter()
            .all(|bits| mode & bits != *bits)
        {
            return denied;
        }
    }
    match fs::symlink_metadata(path) {
        Ok(file) if file.is_file() && !file.permissions().readonly() => None,
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        _ => denied,
    }
}

pub(crate) fn inspect(draft: &Draft, sources: Sources) -> Preflight {
    let Stats { points, sh_count } = draft.output(sources);
    let mut check = draft.preflight(sources);
    if points > 0 {
        check.bytes = match draft.format {
            Format::Ply => ply_export::estimated_bytes(points, sh_count),
            Format::SogV2 | Format::SogV3 => {
                let v2 = draft.format == Format::SogV2;
                let version = if v2 { SogVersion::V2 } else { SogVersion::V3 };
                // Validate SH independently so even an oversized SH4 scene
                // reports both reasons, without truncation or fallback.
                if version.validate_shape(1, sh_count).is_err() {
                    push_error_once(
                        &mut check,
                        if v2 && sh_count == 25 {
                            "export.v2_sh4"
                        } else {
                            "export.bad_sh"
                        },
                    );
                }
                if points > version.point_limit(sh_count) {
                    push_error_once(
                        &mut check,
                        if v2 {
                            "export.v2_limit"
                        } else {
                            "export.v3_limit"
                        },
                    );
                }
                version.estimated_bytes(points, sh_count)
            }
        };
    }
    if !draft.path.trim().is_empty()
        && let Some(error) = destination(Path::new(&draft.path))
    {
        push_error_once(&mut check, error);
    }
    check
}

fn push_error_once(check: &mut Preflight, error: &'static str) {
    if !check.errors.contains(&error) {
        check.errors.push(error);
    }
}

#[derive(Default)]
pub(crate) struct Session {
    pub(crate) draft: Draft,
    pub(crate) browse: bool,
    pub(crate) picking: bool,
    pub(crate) warning: Option<&'static str>,
    picker: Dialogs,
}

impl Session {
    pub(crate) fn launch(&mut self, frame: &eframe::Frame, context: &egui::Context, filter: &str) {
        let ext = self.draft.format.extension();
        let file_name = format!("model.{ext}");
        let mut port = SaveAs {
            native: Native {
                frame,
                context,
                filter: Some((filter, &[ext])),
            },
            file_name: &file_name,
        };
        self.browse = false;
        self.warning = None;
        self.picking = self.picker.save_file(&mut port).is_some();
    }

    pub(crate) fn poll(&mut self) {
        if let Some((_, outcome)) = self.picker.take() {
            self.receive(outcome);
        }
    }

    pub(crate) fn receive(&mut self, outcome: Outcome) {
        self.picking = false;
        self.warning = match outcome {
            Outcome::Selected(mut path) => {
                path.set_extension(self.draft.format.extension());
                if let Some(path) = path.to_str() {
                    self.draft.path = path.into();
                    None
                } else {
                    Some("picker.unavailable")
                }
            }
            Outcome::Cancelled => None,
            Outcome::PermissionDenied => Some("picker.denied"),
            Outcome::BackendUnavailable | Outcome::CancelledOrUnavailable => {
                Some("picker.unavailable")
            }
        };
    }
}
