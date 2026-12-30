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

#[derive(Clone, Debug, Default)]
pub struct FontLoadResult {
    pub faces: Vec<FontFace>,
    pub diagnostics: Vec<FontDiagnostic>,
    pub reads: u32,
    pub byte_allocations: u32,
}

#[derive(Clone, Debug)]
pub struct FontFace {
    pub path: PathBuf,
    pub index: u32,
    pub data: Arc<FontData>,
}

#[derive(Default)]
pub struct FontManager {
    cached: Option<FontLoadResult>,
    language: Option<Language>,
    scans: u32,
    set_fonts_calls: u32,
    candidates: Option<Vec<Candidate>>,
}

impl FontManager {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn with_candidates(candidates: Vec<Candidate>) -> Self {
        Self {
            candidates: Some(candidates),
            ..Self::default()
        }
    }

    /// Install the cached font definitions once for each requested language.
    /// Missing or invalid CJK fonts leave egui's built-in English definitions in
    /// place and return a structured diagnostic.
    pub fn apply(&mut self, ctx: &egui::Context, requested: Language) -> Language {
        if self.language == Some(requested) {
            return self.effective_language(requested);
        }
        if requested == Language::Zh && self.cached.is_none() {
            self.scans += 1;
            let candidates = self.candidates.clone().unwrap_or_else(platform_candidates);
            self.cached = Some(discover_system_fonts(&candidates));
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
    if let Some(face) = result.faces.first() {
        let name = "pensieve-system-cjk-0".to_owned();
        definitions
            .font_data
            .insert(name.clone(), Arc::clone(&face.data));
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
        let root = PathBuf::from("/System/Library/Fonts");
        return [
            "PingFang.ttc",
            "Hiragino Sans GB.ttc",
            "STHeiti Medium.ttc",
            "STHeiti Light.ttc",
        ]
        .into_iter()
        .map(|name| Candidate {
            path: root.join(name),
            root: root.clone(),
        })
        .collect();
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

fn discover_system_fonts(candidates: &[Candidate]) -> FontLoadResult {
    let mut result = FontLoadResult::default();
    for candidate in candidates {
        result.reads += 1;
        match load_candidate(&candidate.root, &candidate.path) {
            Ok(face) => {
                result.faces.push(face);
                result.byte_allocations += 1;
                break;
            }
            Err(issue) => result.diagnostics.push(FontDiagnostic {
                path: candidate.path.clone(),
                issue,
            }),
        }
    }
    result
}

fn load_candidate(root: &Path, path: &Path) -> Result<FontFace, FontIssue> {
    let bytes = read_trusted_bounded(root, path)?;
    let file = skrifa::raw::FileRef::new(&bytes).map_err(|_| FontIssue::InvalidCollection)?;
    let count = match &file {
        skrifa::raw::FileRef::Font(_) => 1,
        skrifa::raw::FileRef::Collection(collection) => collection.len(),
    };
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
        let mut data = FontData::from_owned(bytes);
        data.index = index;
        return Ok(FontFace {
            path: path.to_owned(),
            index,
            data: Arc::new(data),
        });
    }
    Err(first_issue.unwrap_or(FontIssue::InvalidFace(0)))
}

fn has_required_glyphs(font: &FontRef<'_>) -> bool {
    let charmap = font.charmap();
    REQUIRED_CJK.iter().all(|ch| charmap.map(*ch).is_some())
}

fn read_trusted_bounded(root: &Path, path: &Path) -> Result<Vec<u8>, FontIssue> {
    if !is_lexically_below(root, path) {
        return Err(FontIssue::UntrustedPath);
    }
    let canonical_root = fs::canonicalize(root).map_err(|_| FontIssue::UntrustedPath)?;
    let canonical_path = fs::canonicalize(path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            FontIssue::Missing
        } else {
            FontIssue::UntrustedPath
        }
    })?;
    if !canonical_path.starts_with(&canonical_root) {
        return Err(FontIssue::UntrustedPath);
    }
    let preflight = fs::metadata(&canonical_path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            FontIssue::Missing
        } else {
            FontIssue::ReadFailed
        }
    })?;
    if !preflight.is_file() {
        return Err(FontIssue::NotRegularFile);
    }
    if preflight.len() > MAX_FONT_BYTES {
        return Err(FontIssue::TooLarge);
    }
    let mut file = File::open(&canonical_path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            FontIssue::Missing
        } else {
            FontIssue::ReadFailed
        }
    })?;
    let metadata = file.metadata().map_err(|_| FontIssue::ReadFailed)?;
    if !metadata.is_file() {
        return Err(FontIssue::NotRegularFile);
    }
    if metadata.len() > MAX_FONT_BYTES {
        return Err(FontIssue::TooLarge);
    }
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
const TTC_BYTES: &[u8] = &[
    116, 116, 99, 102, 0, 1, 0, 0, 0, 0, 0, 3, 0, 0, 0, 24, 0, 0, 3, 224, 0, 0, 6, 160, 0, 1, 0, 0,
    0, 10, 0, 128, 0, 3, 0, 32, 79, 83, 47, 50, 69, 65, 69, 231, 0, 0, 1, 168, 0, 0, 0, 96, 99,
    109, 97, 112, 0, 12, 0, 182, 0, 0, 2, 8, 0, 0, 0, 52, 103, 108, 121, 102, 241, 194, 56, 12, 0,
    0, 0, 196, 0, 0, 0, 78, 104, 101, 97, 100, 198, 123, 254, 158, 0, 0, 1, 64, 0, 0, 0, 54, 104,
    104, 101, 97, 6, 66, 3, 234, 0, 0, 1, 132, 0, 0, 0, 36, 104, 109, 116, 120, 3, 232, 0, 0, 0, 0,
    1, 120, 0, 0, 0, 10, 108, 111, 99, 97, 0, 52, 0, 26, 0, 0, 1, 52, 0, 0, 0, 10, 109, 97, 120,
    112, 0, 6, 0, 6, 0, 0, 1, 20, 0, 0, 0, 32, 110, 97, 109, 101, 218, 76, 159, 196, 0, 0, 2, 60,
    0, 0, 1, 110, 112, 111, 115, 116, 52, 117, 156, 155, 0, 0, 3, 172, 0, 0, 0, 51, 0, 1, 0, 100,
    0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0, 1, 0,
    100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0,
    1, 0, 100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3,
    32, 0, 0, 0, 1, 0, 0, 0, 4, 0, 4, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 0, 26, 0, 39, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 120, 53, 29, 218,
    95, 15, 60, 245, 0, 1, 3, 232, 0, 0, 0, 0, 124, 37, 157, 192, 0, 0, 0, 0, 231, 90, 28, 22, 0,
    100, 0, 100, 3, 132, 3, 132, 0, 0, 0, 3, 0, 2, 0, 0, 0, 0, 0, 0, 3, 232, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 0, 0, 3, 32, 255, 56, 0, 0, 3, 232, 0, 0, 0, 200, 3, 32, 0, 1, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 3, 3, 232, 1, 144, 0, 5, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 63, 63, 63, 63, 0, 0, 0, 97, 0, 99, 3, 32, 255, 56, 0, 0, 3, 32, 0, 200, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 20, 0, 3,
    0, 1, 0, 0, 0, 20, 0, 4, 0, 32, 0, 0, 0, 4, 0, 4, 0, 1, 0, 0, 0, 99, 255, 255, 0, 0, 0, 97,
    255, 255, 255, 160, 0, 1, 0, 0, 0, 0, 0, 0, 0, 12, 0, 150, 0, 1, 0, 0, 0, 0, 0, 1, 0, 13, 0, 0,
    0, 1, 0, 0, 0, 0, 0, 2, 0, 7, 0, 13, 0, 1, 0, 0, 0, 0, 0, 3, 0, 21, 0, 20, 0, 1, 0, 0, 0, 0, 0,
    4, 0, 21, 0, 20, 0, 1, 0, 0, 0, 0, 0, 5, 0, 11, 0, 41, 0, 1, 0, 0, 0, 0, 0, 6, 0, 20, 0, 52, 0,
    3, 0, 1, 4, 9, 0, 1, 0, 26, 0, 72, 0, 3, 0, 1, 4, 9, 0, 2, 0, 14, 0, 98, 0, 3, 0, 1, 4, 9, 0,
    3, 0, 42, 0, 112, 0, 3, 0, 1, 4, 9, 0, 4, 0, 42, 0, 112, 0, 3, 0, 1, 4, 9, 0, 5, 0, 22, 0, 154,
    0, 3, 0, 1, 4, 9, 0, 6, 0, 40, 0, 176, 83, 121, 110, 116, 104, 101, 116, 105, 99, 32, 67, 74,
    75, 82, 101, 103, 117, 108, 97, 114, 83, 121, 110, 116, 104, 101, 116, 105, 99, 32, 67, 74, 75,
    32, 82, 101, 103, 117, 108, 97, 114, 86, 101, 114, 115, 105, 111, 110, 32, 49, 46, 48, 83, 121,
    110, 116, 104, 101, 116, 105, 99, 67, 74, 75, 45, 82, 101, 103, 117, 108, 97, 114, 0, 83, 0,
    121, 0, 110, 0, 116, 0, 104, 0, 101, 0, 116, 0, 105, 0, 99, 0, 32, 0, 67, 0, 74, 0, 75, 0, 82,
    0, 101, 0, 103, 0, 117, 0, 108, 0, 97, 0, 114, 0, 83, 0, 121, 0, 110, 0, 116, 0, 104, 0, 101,
    0, 116, 0, 105, 0, 99, 0, 32, 0, 67, 0, 74, 0, 75, 0, 32, 0, 82, 0, 101, 0, 103, 0, 117, 0,
    108, 0, 97, 0, 114, 0, 86, 0, 101, 0, 114, 0, 115, 0, 105, 0, 111, 0, 110, 0, 32, 0, 49, 0, 46,
    0, 48, 0, 83, 0, 121, 0, 110, 0, 116, 0, 104, 0, 101, 0, 116, 0, 105, 0, 99, 0, 67, 0, 74, 0,
    75, 0, 45, 0, 82, 0, 101, 0, 103, 0, 117, 0, 108, 0, 97, 0, 114, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 1, 2, 1, 3,
    1, 4, 2, 103, 48, 2, 103, 49, 2, 103, 50, 0, 0, 1, 0, 0, 0, 10, 0, 128, 0, 3, 0, 32, 79, 83,
    47, 50, 147, 12, 229, 253, 0, 0, 5, 160, 0, 0, 0, 96, 99, 109, 97, 112, 146, 185, 22, 187, 0,
    0, 6, 0, 0, 0, 0, 92, 103, 108, 121, 102, 41, 208, 41, 203, 0, 0, 4, 140, 0, 0, 0, 156, 104,
    101, 97, 100, 198, 123, 254, 158, 0, 0, 5, 88, 0, 0, 0, 54, 104, 104, 101, 97, 6, 66, 3, 234,
    0, 0, 1, 132, 0, 0, 0, 36, 104, 109, 116, 120, 3, 232, 0, 0, 0, 0, 5, 144, 0, 0, 0, 16, 108,
    111, 99, 97, 0, 117, 0, 156, 0, 0, 5, 72, 0, 0, 0, 16, 109, 97, 120, 112, 0, 9, 0, 6, 0, 0, 5,
    40, 0, 0, 0, 32, 110, 97, 109, 101, 218, 76, 159, 196, 0, 0, 2, 60, 0, 0, 1, 110, 112, 111,
    115, 116, 8, 75, 208, 173, 0, 0, 6, 92, 0, 0, 0, 66, 0, 1, 0, 100, 0, 100, 3, 132, 3, 132, 0,
    3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0, 1, 0, 100, 0, 100, 3, 132, 3,
    132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0, 1, 0, 100, 0, 100, 3,
    132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0, 1, 0, 100, 0,
    100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0, 1, 0,
    100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3, 32, 0,
    1, 0, 100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3,
    32, 0, 1, 0, 0, 0, 7, 0, 4, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 13, 0, 26, 0, 39, 0, 52, 0, 65, 0, 78, 0, 1, 0, 0, 0, 1, 0, 0, 158, 243,
    69, 173, 95, 15, 60, 245, 0, 1, 3, 232, 0, 0, 0, 0, 124, 37, 157, 192, 0, 0, 0, 0, 231, 90, 28,
    22, 0, 100, 0, 100, 3, 132, 3, 132, 0, 0, 0, 3, 0, 2, 0, 0, 0, 0, 0, 0, 3, 232, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 232, 1, 144, 0, 5, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 63, 63, 63, 63, 0, 0, 78, 45, 152, 121, 3, 32, 255, 56, 0, 0, 3, 32, 0, 200, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 20, 0, 3,
    0, 1, 0, 0, 0, 20, 0, 4, 0, 72, 0, 0, 0, 14, 0, 8, 0, 2, 0, 6, 78, 45, 91, 87, 101, 135, 117,
    76, 139, 239, 152, 121, 255, 255, 0, 0, 78, 45, 91, 87, 101, 135, 117, 76, 139, 239, 152, 121,
    255, 255, 177, 212, 164, 175, 154, 123, 138, 183, 116, 22, 103, 139, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 2, 103, 48, 2, 103, 49, 2,
    103, 50, 2, 103, 51, 2, 103, 52, 2, 103, 53, 0, 0, 0, 1, 0, 0, 0, 10, 0, 128, 0, 3, 0, 32, 79,
    83, 47, 50, 147, 12, 229, 253, 0, 0, 5, 160, 0, 0, 0, 96, 99, 109, 97, 112, 146, 185, 22, 187,
    0, 0, 6, 0, 0, 0, 0, 92, 103, 108, 121, 102, 41, 208, 41, 203, 0, 0, 4, 140, 0, 0, 0, 156, 104,
    101, 97, 100, 198, 123, 254, 158, 0, 0, 5, 88, 0, 0, 0, 54, 104, 104, 101, 97, 6, 66, 3, 234,
    0, 0, 1, 132, 0, 0, 0, 36, 104, 109, 116, 120, 3, 232, 0, 0, 0, 0, 5, 144, 0, 0, 0, 16, 108,
    111, 99, 97, 0, 117, 0, 156, 0, 0, 5, 72, 0, 0, 0, 16, 109, 97, 120, 112, 0, 9, 0, 6, 0, 0, 5,
    40, 0, 0, 0, 32, 110, 97, 109, 101, 218, 76, 159, 196, 0, 0, 2, 60, 0, 0, 1, 110, 112, 111,
    115, 116, 8, 75, 208, 173, 0, 0, 6, 92, 0, 0, 0, 66,
];
#[cfg(test)]
const LATIN_BYTES: &[u8] = &[
    0, 1, 0, 0, 0, 10, 0, 128, 0, 3, 0, 32, 79, 83, 47, 50, 69, 65, 69, 231, 0, 0, 1, 40, 0, 0, 0,
    96, 99, 109, 97, 112, 0, 12, 0, 182, 0, 0, 1, 148, 0, 0, 0, 52, 103, 108, 121, 102, 241, 194,
    56, 12, 0, 0, 1, 212, 0, 0, 0, 78, 104, 101, 97, 100, 98, 252, 68, 200, 0, 0, 0, 172, 0, 0, 0,
    54, 104, 104, 101, 97, 6, 66, 3, 234, 0, 0, 0, 228, 0, 0, 0, 36, 104, 109, 116, 120, 3, 232, 0,
    0, 0, 0, 1, 136, 0, 0, 0, 10, 108, 111, 99, 97, 0, 52, 0, 26, 0, 0, 1, 200, 0, 0, 0, 10, 109,
    97, 120, 112, 0, 6, 0, 6, 0, 0, 1, 8, 0, 0, 0, 32, 110, 97, 109, 101, 218, 76, 159, 196, 0, 0,
    2, 36, 0, 0, 1, 110, 112, 111, 115, 116, 52, 117, 156, 155, 0, 0, 3, 148, 0, 0, 0, 51, 0, 1, 0,
    0, 0, 1, 0, 0, 63, 52, 146, 54, 95, 15, 60, 245, 0, 1, 3, 232, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 100, 0, 100, 3, 132, 3, 132, 0, 0, 0, 3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
    3, 32, 255, 56, 0, 0, 3, 232, 0, 0, 0, 200, 3, 32, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 1, 0, 0, 0, 4, 0, 4, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 3, 3, 232, 1, 144, 0, 5, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    63, 63, 63, 63, 0, 0, 0, 97, 0, 99, 3, 32, 255, 56, 0, 0, 3, 32, 0, 200, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 3, 232, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3,
    0, 0, 0, 20, 0, 3, 0, 1, 0, 0, 0, 20, 0, 4, 0, 32, 0, 0, 0, 4, 0, 4, 0, 1, 0, 0, 0, 99, 255,
    255, 0, 0, 0, 97, 255, 255, 255, 160, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 0, 26, 0, 39, 0, 0,
    0, 1, 0, 100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224, 100, 3,
    32, 0, 1, 0, 100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252, 224,
    100, 3, 32, 0, 1, 0, 100, 0, 100, 3, 132, 3, 132, 0, 3, 0, 0, 55, 33, 17, 33, 100, 3, 32, 252,
    224, 100, 3, 32, 0, 0, 0, 0, 0, 12, 0, 150, 0, 1, 0, 0, 0, 0, 0, 1, 0, 13, 0, 0, 0, 1, 0, 0, 0,
    0, 0, 2, 0, 7, 0, 13, 0, 1, 0, 0, 0, 0, 0, 3, 0, 21, 0, 20, 0, 1, 0, 0, 0, 0, 0, 4, 0, 21, 0,
    20, 0, 1, 0, 0, 0, 0, 0, 5, 0, 11, 0, 41, 0, 1, 0, 0, 0, 0, 0, 6, 0, 20, 0, 52, 0, 3, 0, 1, 4,
    9, 0, 1, 0, 26, 0, 72, 0, 3, 0, 1, 4, 9, 0, 2, 0, 14, 0, 98, 0, 3, 0, 1, 4, 9, 0, 3, 0, 42, 0,
    112, 0, 3, 0, 1, 4, 9, 0, 4, 0, 42, 0, 112, 0, 3, 0, 1, 4, 9, 0, 5, 0, 22, 0, 154, 0, 3, 0, 1,
    4, 9, 0, 6, 0, 40, 0, 176, 83, 121, 110, 116, 104, 101, 116, 105, 99, 32, 67, 74, 75, 82, 101,
    103, 117, 108, 97, 114, 83, 121, 110, 116, 104, 101, 116, 105, 99, 32, 67, 74, 75, 32, 82, 101,
    103, 117, 108, 97, 114, 86, 101, 114, 115, 105, 111, 110, 32, 49, 46, 48, 83, 121, 110, 116,
    104, 101, 116, 105, 99, 67, 74, 75, 45, 82, 101, 103, 117, 108, 97, 114, 0, 83, 0, 121, 0, 110,
    0, 116, 0, 104, 0, 101, 0, 116, 0, 105, 0, 99, 0, 32, 0, 67, 0, 74, 0, 75, 0, 82, 0, 101, 0,
    103, 0, 117, 0, 108, 0, 97, 0, 114, 0, 83, 0, 121, 0, 110, 0, 116, 0, 104, 0, 101, 0, 116, 0,
    105, 0, 99, 0, 32, 0, 67, 0, 74, 0, 75, 0, 32, 0, 82, 0, 101, 0, 103, 0, 117, 0, 108, 0, 97, 0,
    114, 0, 86, 0, 101, 0, 114, 0, 115, 0, 105, 0, 111, 0, 110, 0, 32, 0, 49, 0, 46, 0, 48, 0, 83,
    0, 121, 0, 110, 0, 116, 0, 104, 0, 101, 0, 116, 0, 105, 0, 99, 0, 67, 0, 74, 0, 75, 0, 45, 0,
    82, 0, 101, 0, 103, 0, 117, 0, 108, 0, 97, 0, 114, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 1, 2, 1, 3, 1, 4, 2, 103,
    48, 2, 103, 49, 2, 103, 50, 0,
];
#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink};
    use tempfile::tempdir;

    const MAX_TEST_READ: u64 = MAX_FONT_BYTES + 1;

    fn candidate(root: &Path, name: &str, bytes: &[u8]) -> Candidate {
        let path = root.join(name);
        fs::write(&path, bytes).unwrap();
        Candidate {
            root: root.to_owned(),
            path,
        }
    }

    #[test]
    fn controlled_valid_ttc_selects_one_face_and_shares_one_allocation() {
        let dir = tempdir().unwrap();
        let candidate = candidate(dir.path(), "synthetic.ttc", TTC_BYTES);
        let mut manager = FontManager::with_candidates(vec![candidate]);
        let ctx = egui::Context::default();

        assert_eq!(manager.apply(&ctx, Language::En), Language::En);
        assert_eq!(manager.scan_count(), 0);
        assert_eq!(manager.apply(&ctx, Language::Zh), Language::Zh);
        assert_eq!(manager.scan_count(), 1);
        assert_eq!(manager.cached_result().unwrap().reads, 1);
        assert_eq!(manager.cached_result().unwrap().byte_allocations, 1);
        let result = manager.cached_result().unwrap();
        assert_eq!(result.faces.len(), 1);
        assert_eq!(result.faces[0].index, 1);
        assert_eq!(result.faces[0].data.font.len(), TTC_BYTES.len());
        assert!(result.faces[0].data.font.len() <= TTC_BYTES.len());
        assert_eq!(result.byte_allocations, 1);

        let mut definitions = FontDefinitions::default();
        let initial_font_data = definitions.font_data.len();
        append_fallbacks(&mut definitions, result);
        assert_eq!(definitions.font_data.len(), initial_font_data + 1);
        let proportional = &definitions.families[&FontFamily::Proportional];
        let monospace = &definitions.families[&FontFamily::Monospace];
        assert_eq!(proportional.last(), monospace.last());
        let fallback_name = proportional.last().unwrap();
        assert!(Arc::ptr_eq(
            definitions.font_data.get(fallback_name).unwrap(),
            &result.faces[0].data
        ));
        assert!(Arc::strong_count(&result.faces[0].data) >= 2);
        assert_eq!(
            definitions.font_data[fallback_name].font.len(),
            TTC_BYTES.len()
        );
        assert_eq!(manager.set_fonts_count(), 2);
        assert_eq!(manager.apply(&ctx, Language::Zh), Language::Zh);
        assert_eq!(manager.set_fonts_count(), 2);
    }

    #[test]
    fn mac_candidates_are_ordered_and_stop_after_first_valid_face() {
        let dir = tempdir().unwrap();
        let missing = Candidate {
            root: dir.path().to_owned(),
            path: dir.path().join("missing.ttc"),
        };
        let valid = candidate(dir.path(), "valid.ttc", TTC_BYTES);
        let later = candidate(dir.path(), "later.ttc", TTC_BYTES);
        let result = discover_system_fonts(&[missing, valid, later]);
        assert_eq!(result.reads, 2);
        assert_eq!(result.faces.len(), 1);
        assert_eq!(result.diagnostics.len(), 1);
        assert_eq!(result.faces[0].index, 1);
    }

    #[test]
    fn missing_bad_and_no_glyph_candidates_fall_back_with_diagnostics() {
        let dir = tempdir().unwrap();
        let missing = Candidate {
            root: dir.path().to_owned(),
            path: dir.path().join("missing.ttc"),
        };
        let bad = candidate(dir.path(), "bad.ttc", b"not a font");
        let latin = candidate(dir.path(), "latin.ttf", LATIN_BYTES);
        let mut manager = FontManager::with_candidates(vec![missing, bad, latin]);
        let effective = manager.apply(&egui::Context::default(), Language::Zh);
        assert_eq!(effective, Language::En);
        let result = manager.cached_result().unwrap();
        assert_eq!(result.reads, 3);
        assert!(result.faces.is_empty());
        assert_eq!(result.diagnostics.len(), 3);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.issue == FontIssue::Missing)
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.issue == FontIssue::InvalidCollection)
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| matches!(d.issue, FontIssue::MissingGlyphs(_)))
        );
    }

    #[test]
    fn english_does_not_scan_cjk_and_language_changes_set_fonts_once() {
        let dir = tempdir().unwrap();
        let candidate = Candidate {
            root: dir.path().to_owned(),
            path: dir.path().join("missing.ttc"),
        };
        let mut manager = FontManager::with_candidates(vec![candidate]);
        let ctx = egui::Context::default();
        assert_eq!(manager.apply(&ctx, Language::En), Language::En);
        assert_eq!(manager.apply(&ctx, Language::En), Language::En);
        assert_eq!(manager.scan_count(), 0);
        assert_eq!(manager.set_fonts_count(), 1);
        assert_eq!(manager.apply(&ctx, Language::Zh), Language::En);
        assert_eq!(manager.scan_count(), 1);
        assert_eq!(manager.set_fonts_count(), 2);
    }

    #[test]
    fn rejects_untrusted_nonregular_overlarge_and_bad_face_inputs() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("fonts");
        fs::create_dir(&root).unwrap();
        let outside = dir.path().join("outside.ttf");
        fs::write(&outside, LATIN_BYTES).unwrap();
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
        let overlarge = root.join("overlarge.ttc");
        let file = File::create(&overlarge).unwrap();
        file.set_len(MAX_TEST_READ).unwrap();
        assert_eq!(
            read_trusted_bounded(&root, &overlarge),
            Err(FontIssue::TooLarge)
        );
        let inside = root.join("inside.ttf");
        fs::write(&inside, LATIN_BYTES).unwrap();
        let outside_link = root.join("outside-link.ttf");
        symlink(&outside, &outside_link).unwrap();
        assert_eq!(
            read_trusted_bounded(&root, &outside_link),
            Err(FontIssue::UntrustedPath)
        );
        assert!(FontRef::from_index(TTC_BYTES, 99).is_err());
        assert!(FontRef::from_index(TTC_BYTES, u32::MAX).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn fifo_font_candidate_is_rejected_before_open() {
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }

        let dir = tempdir().unwrap();
        let fifo = dir.path().join("font.fifo");
        assert!(
            std::process::Command::new("/usr/bin/mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let _cleanup = Cleanup(fifo.clone());
        let started = std::time::Instant::now();
        assert_eq!(
            read_trusted_bounded(dir.path(), &fifo),
            Err(FontIssue::NotRegularFile)
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }
}
