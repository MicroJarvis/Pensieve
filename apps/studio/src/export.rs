//! Read-only Studio bridge for the draft. Never clone a point buffer or call
//! the publisher. A picker mailbox belongs to exactly one open wizard.
use super::{NodeKind, Studio, egui};
use pensieve_io::{ply_export, sog::SogVersion};
use pensieve_studio::dialogs::{Dialogs, Native, Outcome, SaveAs};
use pensieve_ui::export::{Draft, Format, Preflight, Sources, Stats};
use std::{fs, io::ErrorKind, path::Path};

impl Studio {
    pub(crate) fn export_sources(&self) -> Sources {
        let mut sources = Sources::default();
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
            let Some(host) = self.assets.get(asset) else {
                continue;
            };
            let params = host.points().parameters();
            let include = |stats: &mut Stats| {
                stats.points = stats.points.saturating_add(params.len());
                stats.sh_count = stats.sh_count.max(params.sh_count());
            };
            include(&mut sources.scene);
            if selected || selected_group.is_some() {
                include(&mut sources.selected);
            }
        }
        sources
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
