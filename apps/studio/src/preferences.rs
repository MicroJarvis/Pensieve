//! UI-only preference persistence with safe defaults and path rendering.

use pensieve_gpu::Budget;
use pensieve_ui::{
    hud::{Backdrop, Overlays},
    i18n::Language,
};
use serde_json::{Map, Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read},
    path::{Path, PathBuf},
};

const MAX_PREFERENCE_BYTES: u64 = 64 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct UiPreferences {
    pub language: Language,
    pub overlays: Overlays,
    pub interface_scale: f32,
    pub show_tooltips: bool,
    pub left_panel_width: Option<f32>,
    pub right_panel_width: Option<f32>,
    pub recent_projects: Vec<RecentProject>,
    pub budget: Budget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecentProject {
    pub path: PathBuf,
    pub opened_at: u64,
}

impl Default for UiPreferences {
    fn default() -> Self {
        Self {
            language: Language::En,
            overlays: Default::default(),
            interface_scale: 1.0,
            show_tooltips: true,
            left_panel_width: None,
            right_panel_width: None,
            recent_projects: Vec::new(),
            budget: Budget::Standard,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreferenceIssue {
    Missing,
    Unreadable,
    Invalid,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreferenceLoad {
    pub preferences: UiPreferences,
    pub issue: Option<PreferenceIssue>,
}

impl UiPreferences {
    pub fn load(path: &Path) -> PreferenceLoad {
        let preflight = match fs::metadata(path) {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Unreadable),
                };
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Missing),
                };
            }
            Err(_) => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Unreadable),
                };
            }
        };
        if preflight.len() > MAX_PREFERENCE_BYTES {
            return PreferenceLoad {
                preferences: Self::default(),
                issue: Some(PreferenceIssue::Invalid),
            };
        }
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Missing),
                };
            }
            Err(_) => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Unreadable),
                };
            }
        };
        let metadata = match file.metadata() {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Unreadable),
                };
            }
            Err(_) => {
                return PreferenceLoad {
                    preferences: Self::default(),
                    issue: Some(PreferenceIssue::Unreadable),
                };
            }
        };
        if metadata.len() > MAX_PREFERENCE_BYTES {
            return PreferenceLoad {
                preferences: Self::default(),
                issue: Some(PreferenceIssue::Invalid),
            };
        }
        let mut bytes = Vec::new();
        if file
            .by_ref()
            .take(MAX_PREFERENCE_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() as u64 > MAX_PREFERENCE_BYTES
        {
            return PreferenceLoad {
                preferences: Self::default(),
                issue: Some(PreferenceIssue::Unreadable),
            };
        }
        match Self::from_json(&bytes) {
            Some(preferences) => PreferenceLoad {
                preferences,
                issue: None,
            },
            None => PreferenceLoad {
                preferences: Self::default(),
                issue: Some(PreferenceIssue::Invalid),
            },
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let parent = path.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "preference path has no parent")
        })?;
        fs::create_dir_all(parent)?;
        let file_name = path.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "preference path has no file name",
            )
        })?;
        let temporary = (0..100)
            .map(|suffix| parent.join(format!(".{}.{}.tmp", file_name.to_string_lossy(), suffix)))
            .find(|candidate| !candidate.exists())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::AlreadyExists, "preference temp path busy")
            })?;
        let bytes = self.to_json();
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path).inspect_err(|_| {
            let _ = fs::remove_file(&temporary);
        })
    }

    pub fn record_recent(&mut self, path: &Path, opened_at: u64) {
        let path = path.to_path_buf();
        self.recent_projects.retain(|entry| entry.path != path);
        self.recent_projects
            .insert(0, RecentProject { path, opened_at });
        self.recent_projects.truncate(12);
    }

    pub fn remove_recent(&mut self, path: &Path) {
        self.recent_projects.retain(|entry| entry.path != path);
    }

    pub fn relocate_recent(&mut self, old: &Path, new: &Path, opened_at: u64) -> bool {
        let Some(index) = self
            .recent_projects
            .iter()
            .position(|entry| entry.path == old)
        else {
            return false;
        };
        let mut entry = self.recent_projects.remove(index);
        self.recent_projects
            .retain(|candidate| candidate.path != new);
        entry.path = new.to_path_buf();
        entry.opened_at = opened_at;
        self.recent_projects
            .insert(index.min(self.recent_projects.len()), entry);
        true
    }

    pub fn to_json(&self) -> Vec<u8> {
        json!({
            "language": self.language.as_str(),
            "grid": self.overlays.grid,
            "axes": self.overlays.axes,
            "centers": self.overlays.centers,
            "centers_alpha": self.overlays.centers_alpha,
            "backdrop": self.overlays.backdrop.id(),
            "interface_scale": self.interface_scale,
            "show_tooltips": self.show_tooltips,
            "left_panel_width": self.left_panel_width,
            "right_panel_width": self.right_panel_width,
            "recent_projects": self.recent_projects.iter().map(|entry| json!({
                "path": entry.path.to_string_lossy(),
                "opened_at": entry.opened_at,
            })).collect::<Vec<_>>(),
            "gpu_budget": self.budget.to_string(),
        })
        .to_string()
        .into_bytes()
    }

    fn from_json(bytes: &[u8]) -> Option<Self> {
        let value: Value = serde_json::from_slice(bytes).ok()?;
        let object = value.as_object()?;
        let language = object.get("language")?.as_str().and_then(Language::parse)?;
        let interface_scale = object.get("interface_scale")?.as_f64()? as f32;
        if !interface_scale.is_finite() || !(0.5..=2.0).contains(&interface_scale) {
            return None;
        }
        let show_tooltips = object.get("show_tooltips")?.as_bool()?;
        let left_panel_width = optional_width(object, "left_panel_width")?;
        let right_panel_width = optional_width(object, "right_panel_width")?;
        let recent_projects = object
            .get("recent_projects")
            .and_then(Value::as_array)
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| {
                        let object = entry.as_object()?;
                        Some(RecentProject {
                            path: PathBuf::from(object.get("path")?.as_str()?),
                            opened_at: object.get("opened_at")?.as_u64()?,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let budget = match object.get("gpu_budget").and_then(Value::as_str) {
            Some(value) => value.parse::<Budget>().ok()?,
            None => Budget::Standard,
        };
        let flag = |name: &str| object.get(name).map_or(Some(false), Value::as_bool);
        let backdrop = match object.get("backdrop") {
            None => Backdrop::default(),
            Some(id) => Backdrop::ALL
                .into_iter()
                .find(|b| id.as_str() == Some(b.id()))?,
        };
        Some(Self {
            overlays: Overlays {
                grid: flag("grid")?,
                axes: flag("axes")?,
                centers: flag("centers")?,
                centers_alpha: object
                    .get("centers_alpha")
                    .and_then(Value::as_u64)
                    .and_then(|value| u8::try_from(value).ok())
                    .filter(|value| (20..=100).contains(value))
                    .unwrap_or(100),
                backdrop,
            },
            language,
            interface_scale,
            show_tooltips,
            left_panel_width,
            right_panel_width,
            recent_projects,
            budget,
        })
    }
}

fn optional_width(object: &Map<String, Value>, key: &str) -> Option<Option<f32>> {
    match object.get(key) {
        Some(Value::Null) => Some(None),
        Some(value) => {
            let width = value.as_f64()? as f32;
            (width.is_finite() && (120.0..=1200.0).contains(&width)).then_some(Some(width))
        }
        None => Some(None),
    }
}

/// Preserve the original path bytes and produce a safe, copyable rendering.
pub fn escaped_path(path: &Path) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        escape_bytes(path.as_os_str().as_bytes())
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy()
            .chars()
            .flat_map(|ch| {
                if ch.is_ascii_graphic() || ch == ' ' {
                    ch.to_string()
                } else {
                    format!("\\u{{{:X}}}", ch as u32)
                }
                .chars()
                .collect::<Vec<_>>()
            })
            .collect()
    }
}

#[cfg(unix)]
fn escape_bytes(bytes: &[u8]) -> String {
    let mut output = String::new();
    for byte in bytes {
        match byte {
            b' '..=b'~' if *byte != b'\\' => output.push(*byte as char),
            b'\\' => output.push_str("\\\\"),
            _ => output.push_str(&format!("\\x{byte:02X}")),
        }
    }
    output
}

/// Construct a preference path without touching any project document path.
pub fn preference_path(config_dir: &Path) -> PathBuf {
    config_dir.join("pensieve-ui.json")
}

/// Use a user configuration directory even when Studio starts in a project.
pub fn user_preferences() -> Option<PathBuf> {
    let home = |key| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let base = if cfg!(target_os = "macos") {
        home("HOME")?.join("Library/Application Support")
    } else if cfg!(windows) {
        home("APPDATA")?
    } else {
        home("XDG_CONFIG_HOME").or_else(|| home("HOME").map(|p| p.join(".config")))?
    };
    Some(preference_path(&base.join("Pensieve")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::ffi::OsStrExt};
    use tempfile::tempdir;

    #[test]
    fn preference_round_trip_and_invalid_fallback() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ui.json");
        let expected = UiPreferences {
            language: Language::Zh,
            overlays: Overlays {
                grid: true,
                axes: false,
                centers: false,
                centers_alpha: 100,
                backdrop: Backdrop::Checker,
            },
            interface_scale: 1.25,
            show_tooltips: false,
            left_panel_width: Some(320.0),
            right_panel_width: None,
            recent_projects: Vec::new(),
            budget: Budget::Standard,
        };
        expected.save(&path).unwrap();
        assert_eq!(UiPreferences::load(&path).preferences, expected);
        fs::write(&path, br#"{"language":"xx","interface_scale":99}"#).unwrap();
        assert_eq!(
            UiPreferences::load(&path).issue,
            Some(PreferenceIssue::Invalid)
        );
        assert_eq!(
            UiPreferences::load(&path).preferences,
            UiPreferences::default()
        );
    }

    #[test]
    fn recent_projects_round_trip_relocation_and_removal_are_metadata_only() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ui.json");
        let old = dir.path().join("old.pensieve");
        let new = dir.path().join("new.pensieve");
        let mut preferences = UiPreferences::default();
        preferences.record_recent(&old, 10);
        preferences.record_recent(&old, 20);
        assert_eq!(preferences.recent_projects.len(), 1);
        assert!(preferences.relocate_recent(&old, &new, 30));
        preferences.save(&path).unwrap();
        assert_eq!(UiPreferences::load(&path).preferences, preferences);
        preferences.remove_recent(&new);
        assert!(preferences.recent_projects.is_empty());
        assert!(!old.exists() && !new.exists());
    }

    #[test]
    fn relocation_deduplicates_an_existing_target_path() {
        let dir = tempdir().unwrap();
        let old = dir.path().join("old.pensieve");
        let target = dir.path().join("target.pensieve");
        let mut preferences = UiPreferences::default();
        preferences.record_recent(&target, 10);
        preferences.record_recent(&old, 20);
        assert!(preferences.relocate_recent(&old, &target, 30));
        assert_eq!(preferences.recent_projects.len(), 1);
        assert_eq!(preferences.recent_projects[0].path, target);
        assert_eq!(preferences.recent_projects[0].opened_at, 30);
    }

    #[test]
    fn old_preferences_without_recent_projects_load_with_an_empty_list() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("legacy.json");
        fs::write(
            &path,
            br#"{"language":"en-US","interface_scale":1.0,"show_tooltips":true}"#,
        )
        .unwrap();
        let loaded = UiPreferences::load(&path);
        assert_eq!(loaded.issue, None);
        assert!(loaded.preferences.recent_projects.is_empty());
    }

    #[test]
    fn overlays_round_trip_independently_and_legacy_preferences_keep_their_language() {
        let legacy=br#"{"language":"zh-CN","interface_scale":1.25,"show_tooltips":false,"left_panel_width":260}"#;
        let mut prefs = UiPreferences::from_json(legacy).unwrap();
        assert_eq!(prefs.language, Language::Zh);
        assert_eq!(prefs.left_panel_width, Some(260.));
        assert_eq!(prefs.overlays, Overlays::default());
        for grid in [true, false] {
            for axes in [true, false] {
                for backdrop in Backdrop::ALL {
                    prefs.overlays = Overlays {
                        grid,
                        axes,
                        centers: false,
                        centers_alpha: 100,
                        backdrop,
                    };
                    assert_eq!(UiPreferences::from_json(&prefs.to_json()).unwrap(), prefs);
                }
            }
        }
        for (field, invalid) in [
            ("grid", json!(1)),
            ("axes", json!("true")),
            ("backdrop", json!("unknown")),
        ] {
            let mut value: Value = serde_json::from_slice(legacy).unwrap();
            value[field] = invalid;
            assert!(UiPreferences::from_json(value.to_string().as_bytes()).is_none());
        }
    }

    #[test]
    fn unreadable_or_missing_preferences_fall_back_without_panic() {
        let dir = tempdir().unwrap();
        let missing = UiPreferences::load(&dir.path().join("missing.json"));
        assert_eq!(missing.issue, Some(PreferenceIssue::Missing));
        let directory = dir.path().join("directory");
        fs::create_dir(&directory).unwrap();
        let unreadable = UiPreferences::load(&directory);
        assert_eq!(unreadable.issue, Some(PreferenceIssue::Unreadable));
    }

    #[test]
    fn escaped_path_preserves_non_utf8_bytes() {
        let raw = b"project-\xff\x00.pensieve";
        let path = Path::new(std::ffi::OsStr::from_bytes(raw));
        let rendered = escaped_path(path);
        assert!(rendered.contains("\\xFF"));
        assert!(rendered.contains("\\x00"));
    }

    #[test]
    fn oversized_or_nonregular_preferences_fall_back_without_reading_unbounded_data() {
        let dir = tempdir().unwrap();
        let oversized = dir.path().join("oversized.json");
        fs::write(&oversized, vec![b' '; MAX_PREFERENCE_BYTES as usize + 1]).unwrap();
        let loaded = UiPreferences::load(&oversized);
        assert_eq!(loaded.preferences, UiPreferences::default());
        assert_eq!(loaded.issue, Some(PreferenceIssue::Invalid));

        let directory = dir.path().join("directory.json");
        fs::create_dir(&directory).unwrap();
        let loaded = UiPreferences::load(&directory);
        assert_eq!(loaded.preferences, UiPreferences::default());
        assert_eq!(loaded.issue, Some(PreferenceIssue::Unreadable));
    }

    #[cfg(unix)]
    #[test]
    fn fifo_preferences_fall_back_before_open() {
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }

        let dir = tempdir().unwrap();
        let fifo = dir.path().join("preferences.fifo");
        assert!(
            std::process::Command::new("/usr/bin/mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let _cleanup = Cleanup(fifo.clone());
        let started = std::time::Instant::now();
        let loaded = UiPreferences::load(&fifo);
        assert_eq!(loaded.preferences, UiPreferences::default());
        assert_eq!(loaded.issue, Some(PreferenceIssue::Unreadable));
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }
}
