//! The wizard inspects metadata only. Resolve exactly one published version
//! when confirmed. Training results already carry their own version.
use super::{NodeKind, Studio, egui};
use pensieve_application::{
    export::{self, Export, Failure, Source},
    viewer::PointVersion,
};
use pensieve_io::{ply_export, sog::SogVersion};
use pensieve_studio::dialogs::{Dialogs, Native, Outcome, SaveAs};
use pensieve_ui::export::{Draft, Format, Preflight, Scope, Sources, Stats};
use std::{fs, io::ErrorKind, path::Path};

#[derive(Default)]
pub(super) struct ScopeInfo {
    pub sources: Sources,
    scene: Vec<PointVersion>,
    selected: Vec<PointVersion>,
}

impl ScopeInfo {
    pub(super) fn single(&self, scope: Scope) -> Option<PointVersion> {
        let instances = match scope {
            Scope::Scene => &self.scene,
            Scope::Selected => &self.selected,
        };
        match instances.as_slice() {
            [version] => Some(*version),
            _ => None,
        }
    }
}

impl Studio {
    pub(crate) fn export_sources(&self) -> Sources {
        self.export_scope().sources
    }

    pub(super) fn export_scope(&self) -> ScopeInfo {
        let mut info = ScopeInfo::default();
        let mut selected_group = None;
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
            let include = |stats: &mut Stats| {
                stats.points = stats.points.saturating_add(params.len());
                stats.sh_count = stats.sh_count.max(params.sh_count());
            };
            include(&mut info.sources.scene);
            info.scene.push(record.version);
            if selected || selected_group.is_some() {
                include(&mut info.sources.selected);
                info.selected.push(record.version);
            }
        }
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
        self.start_export(version, draft, ctx);
    }

    pub(super) fn start_export(
        &mut self,
        version: PointVersion,
        draft: Draft,
        ctx: &egui::Context,
    ) {
        if self.export_active() {
            return;
        }
        let request = || {
            let host = self.viewer.resolve(version).map_err(|_| Failure::Source)?;
            let source = Source::published(&host, version)?;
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
            Export::start(source, format, draft.path.clone().into())
        };
        let task = request();
        self.enqueue_export(version, draft, task);
        ctx.request_repaint();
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
                    check.errors.push(if v2 && sh_count == 25 {
                        "export.v2_sh4"
                    } else {
                        "export.bad_sh"
                    });
                }
                if points > version.point_limit(sh_count) {
                    check.errors.push(if v2 {
                        "export.v2_limit"
                    } else {
                        "export.v3_limit"
                    });
                }
                version.estimated_bytes(points, sh_count)
            }
        };
    }
    if !draft.path.trim().is_empty()
        && let Some(error) = destination(Path::new(&draft.path))
    {
        check.errors.push(error);
    }
    check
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
