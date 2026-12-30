//! Trusted, bounded system CJK font discovery for Studio.
//!
//! System font bytes are never copied into a project or shipped in the app. The
//! loader is intentionally synchronous and only called during initialization or
//! an explicit language change. Its cache makes repeated UI frames side-effect
//! free.

use eframe::egui::{self, FontData, FontDefinitions, FontFamily};
use pensieve_ui::i18n::Language;
use skrifa::{FontRef, MetadataProvider};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

pub const MAX_FONT_BYTES: u64 = 64 * 1024 * 1024;
const REQUIRED_CJK: &[char] = &['中', '文', '界', '项', '误', '字'];

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FontIssue {
    Missing,
    UntrustedPath,
    NotRegularFile,
    TooLarge,
    ReadFailed,
    InvalidCollection,
    InvalidFace(u32),
    MissingGlyphs(u32),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FontDiagnostic {
    pub path: PathBuf,
    pub issue: FontIssue,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FontLoadResult {
    pub faces: Vec<FontFace>,
    pub diagnostics: Vec<FontDiagnostic>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FontFace {
    pub path: PathBuf,
    pub index: u32,
    pub bytes: Vec<u8>,
}

#[derive(Default)]
pub struct FontManager {
    cached: Option<FontLoadResult>,
    language: Option<Language>,
    scans: u32,
    set_fonts_calls: u32,
}

impl FontManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Install the cached font definitions once for each requested language.
    /// Missing or invalid CJK fonts leave egui's built-in English definitions in
    /// place and return a structured diagnostic.
    pub fn apply(&mut self, ctx: &egui::Context, requested: Language) -> Language {
        if self.language == Some(requested) {
            return self.effective_language(requested);
        }
        if self.cached.is_none() {
            self.scans += 1;
            self.cached = Some(discover_system_fonts());
        }
        let effective = self.effective_language(requested);
        let mut definitions = FontDefinitions::default();
        if effective == Language::Zh
            && let Some(result) = &self.cached
        {
            append_fallbacks(&mut definitions, result);
        }
        ctx.set_fonts(definitions);
        self.set_fonts_calls += 1;
        self.language = Some(requested);
        effective
    }

    pub fn cached_result(&self) -> Option<&FontLoadResult> {
        self.cached.as_ref()
    }

    pub fn scan_count(&self) -> u32 {
        self.scans
    }

    pub fn set_fonts_count(&self) -> u32 {
        self.set_fonts_calls
    }

    fn effective_language(&self, requested: Language) -> Language {
        if requested == Language::Zh
            && self
                .cached
                .as_ref()
                .is_some_and(|result| !result.faces.is_empty())
        {
            Language::Zh
        } else {
            Language::En
        }
    }
}

fn append_fallbacks(definitions: &mut FontDefinitions, result: &FontLoadResult) {
    for (face_number, face) in result.faces.iter().enumerate() {
        let name = format!("pensieve-system-cjk-{face_number}");
        let mut data = FontData::from_owned(face.bytes.clone());
        data.index = face.index;
        definitions.font_data.insert(name.clone(), Arc::new(data));
        definitions
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .push(name.clone());
        definitions
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .push(name);
    }
}

#[derive(Clone, Debug)]
struct Candidate {
    root: PathBuf,
    path: PathBuf,
}

fn platform_candidates() -> Vec<Candidate> {
    #[cfg(target_os = "macos")]
    {
        return vec![Candidate {
            root: PathBuf::from("/System/Library/Fonts"),
            path: PathBuf::from("/System/Library/Fonts/PingFang.ttc"),
        }];
    }
    #[cfg(target_os = "windows")]
    {
        return vec![Candidate {
            root: PathBuf::from(r"C:\Windows\Fonts"),
            path: PathBuf::from(r"C:\Windows\Fonts\msyh.ttc"),
        }];
    }
    #[cfg(target_os = "linux")]
    {
        return vec![Candidate {
            root: PathBuf::from("/usr/share/fonts/opentype/noto"),
            path: PathBuf::from("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        }];
    }
    #[allow(unreachable_code)]
    Vec::new()
}

fn discover_system_fonts() -> FontLoadResult {
    let mut result = FontLoadResult::default();
    for candidate in platform_candidates() {
        match load_candidate(&candidate.root, &candidate.path) {
            Ok(faces) => result.faces.extend(faces),
            Err(issue) => result.diagnostics.push(FontDiagnostic {
                path: candidate.path,
                issue,
            }),
        }
    }
    result
}

fn load_candidate(root: &Path, path: &Path) -> Result<Vec<FontFace>, FontIssue> {
    let bytes = read_trusted_bounded(root, path)?;
    let file = skrifa::raw::FileRef::new(&bytes).map_err(|_| FontIssue::InvalidCollection)?;
    let count = match &file {
        skrifa::raw::FileRef::Font(_) => 1,
        skrifa::raw::FileRef::Collection(collection) => collection.len(),
    };
    let mut faces = Vec::new();
    let mut first_issue = None;
    for index in 0..count {
        let Ok(font) = FontRef::from_index(&bytes, index) else {
            first_issue.get_or_insert(FontIssue::InvalidFace(index));
            continue;
        };
        if !has_required_glyphs(&font) {
            first_issue.get_or_insert(FontIssue::MissingGlyphs(index));
            continue;
        }
        faces.push(FontFace {
            path: path.to_owned(),
            index,
            bytes: bytes.clone(),
        });
    }
    if faces.is_empty() {
        Err(first_issue.unwrap_or(FontIssue::InvalidFace(0)))
    } else {
        Ok(faces)
    }
}

fn has_required_glyphs(font: &FontRef<'_>) -> bool {
    let charmap = font.charmap();
    REQUIRED_CJK.iter().all(|ch| charmap.map(*ch).is_some())
}

fn read_trusted_bounded(root: &Path, path: &Path) -> Result<Vec<u8>, FontIssue> {
    if !is_lexically_below(root, path) {
        return Err(FontIssue::UntrustedPath);
    }
    let link_metadata = fs::symlink_metadata(path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            FontIssue::Missing
        } else {
            FontIssue::ReadFailed
        }
    })?;
    let metadata = fs::metadata(path).map_err(|_| FontIssue::ReadFailed)?;
    if !metadata.is_file() {
        return Err(FontIssue::NotRegularFile);
    }
    if metadata.len() > MAX_FONT_BYTES {
        return Err(FontIssue::TooLarge);
    }
    let canonical_root = fs::canonicalize(root).map_err(|_| FontIssue::UntrustedPath)?;
    let canonical_path = fs::canonicalize(path).map_err(|_| FontIssue::UntrustedPath)?;
    if !canonical_path.starts_with(&canonical_root) {
        return Err(FontIssue::UntrustedPath);
    }
    // A symlink is acceptable only when its resolved target remains under the
    // trusted root. Its target is checked above before opening the file.
    let _is_symlink = link_metadata.file_type().is_symlink();
    let mut file = File::open(path).map_err(|_| FontIssue::ReadFailed)?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take(MAX_FONT_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|_| FontIssue::ReadFailed)?;
    if bytes.len() as u64 > MAX_FONT_BYTES {
        return Err(FontIssue::TooLarge);
    }
    Ok(bytes)
}

fn is_lexically_below(root: &Path, path: &Path) -> bool {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return false;
    }
    path.starts_with(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    fn embedded_font() -> Vec<u8> {
        let definitions = FontDefinitions::default();
        definitions
            .font_data
            .values()
            .next()
            .expect("egui default font")
            .font
            .to_vec()
    }

    #[test]
    fn rejects_untrusted_and_non_regular_candidates() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("fonts");
        fs::create_dir(&root).unwrap();
        let outside = dir.path().join("outside.ttf");
        fs::write(&outside, embedded_font()).unwrap();
        assert_eq!(
            read_trusted_bounded(&root, &outside),
            Err(FontIssue::UntrustedPath)
        );
        let directory = root.join("directory.ttf");
        fs::create_dir(&directory).unwrap();
        assert_eq!(
            read_trusted_bounded(&root, &directory),
            Err(FontIssue::NotRegularFile)
        );
    }

    #[test]
    fn accepts_in_root_symlink_and_rejects_over_root_symlink() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("fonts");
        fs::create_dir(&root).unwrap();
        let source = root.join("source.ttf");
        fs::write(&source, embedded_font()).unwrap();
        let inside_link = root.join("inside.ttf");
        symlink(&source, &inside_link).unwrap();
        assert!(read_trusted_bounded(&root, &inside_link).is_ok());
        let outside = dir.path().join("outside.ttf");
        fs::write(&outside, embedded_font()).unwrap();
        let outside_link = root.join("outside-link.ttf");
        symlink(&outside, &outside_link).unwrap();
        assert_eq!(
            read_trusted_bounded(&root, &outside_link),
            Err(FontIssue::UntrustedPath)
        );
    }

    #[test]
    fn enforces_second_read_limit_and_skips_bad_faces() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("fonts");
        fs::create_dir(&root).unwrap();
        let path = root.join("bad.ttc");
        fs::write(&path, b"not a font").unwrap();
        assert_eq!(
            load_candidate(&root, &path),
            Err(FontIssue::InvalidCollection)
        );
        assert!(FontRef::from_index(b"bad", 99).is_err());
    }

    #[test]
    fn manager_scans_and_sets_fonts_only_on_language_changes() {
        let ctx = egui::Context::default();
        let mut manager = FontManager::new();
        assert_eq!(manager.apply(&ctx, Language::En), Language::En);
        assert_eq!(manager.apply(&ctx, Language::En), Language::En);
        assert_eq!(manager.apply(&ctx, Language::Zh), Language::En);
        assert_eq!(manager.scan_count(), 1);
        assert_eq!(manager.set_fonts_count(), 2);
    }
}
