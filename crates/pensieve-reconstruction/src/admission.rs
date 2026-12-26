//! P2-E1-S3. Only the embedded review is trusted. Never probe a path, launch
//! a process, access the network or stage a file to answer a capability query.

use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{Code, Diagnostic, Reconstruction, ScalePolicy};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Component {
    #[serde(rename = "COLMAP")]
    Colmap,
    #[serde(rename = "GLOMAP")]
    Glomap,
    #[serde(rename = "LoopMap")]
    LoopMap,
    #[serde(rename = "FFmpeg")]
    Ffmpeg,
    #[serde(rename = "Pensieve")]
    Pensieve,
    Image,
    Png,
    Tiff,
    ZuneJpeg,
    ZuneCore,
    Fax,
    Weezl,
    Fdeflate,
    Flate2,
    #[serde(rename = "miniz_oxide")]
    MinizOxide,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    /// None for discovery. Some for a manually configured executable.
    Invoke(Option<PathBuf>),
    Format,
    Download,
    Bundle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// In-process headers and pixels, including orientation, for internal fixtures.
    InternalRaster,
    SyntheticV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    InvalidReview,
    NoInvocationGrant,
    NoFormatGrant,
    NoRedistributionGrant,
    UnreviewedResult,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Denial {
    pub component: Component,
    pub action: Action,
    pub reason: Reason,
}

#[derive(Deserialize)]
struct Entry {
    component: Component,
    actions: Actions,
    #[serde(flatten)]
    evidence: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Actions {
    invoke: String,
    format: String,
    download: String,
    bundle: String,
}

type Review = BTreeMap<Component, Option<Scope>>;

fn parse(raw: &str) -> Option<Review> {
    // Pin the same reviewed bytes as check_pose_tools.py before serde can
    // collapse duplicate evidence keys or accept drift in a nonempty field.
    const REVIEWED: &str = "63ff3c05675a69c0c7547ebb6d849dcf649f34fac774b3e73a8190ea03745b57";
    if format!("{:x}", Sha256::digest(raw)) != REVIEWED {
        return None;
    }
    let entries: Vec<Entry> = serde_json::from_str(raw).ok()?;
    let mut review = Review::new();
    for entry in entries {
        let id = entry.component;
        let a = entry.actions;
        // A missing approval anywhere in the linked decoder stack must also
        // disable the top-level raster reader.
        let scope = match id {
            Component::LoopMap
                if a.invoke == "personal-offline-125" && a.format == "same-job-npz-125" =>
            {
                None
            }
            Component::Colmap | Component::Glomap | Component::Ffmpeg if a.format == "pending" => {
                None
            }
            Component::Pensieve if a.format == "synthetic-v1" => Some(Scope::SyntheticV1),
            Component::Image
            | Component::Png
            | Component::Tiff
            | Component::ZuneJpeg
            | Component::ZuneCore
            | Component::Fax
            | Component::Weezl
            | Component::Fdeflate
            | Component::Flate2
            | Component::MinizOxide
                if a.format == "internal-raster" =>
            {
                Some(Scope::InternalRaster)
            }
            _ => return None,
        };
        let keys = [
            "version",
            "source",
            "inputs",
            "runtime",
            "license",
            "evidence",
            "evidence_sha256",
            "reviewed",
            "reviewer",
            "pending",
        ];
        if entry.evidence.len() != keys.len()
            || !keys
                .iter()
                .all(|k| entry.evidence.get(*k).is_some_and(|s| !s.trim().is_empty()))
            || (id != Component::LoopMap && !matches!(a.invoke.as_str(), "pending" | "denied"))
            || a.bundle != "pending"
            || a.download != "denied"
            || review.insert(id, scope).is_some()
        {
            return None;
        }
    }
    // Closed Component enum, one unique row per component.
    (review.len() == 15).then_some(review)
}

/// Necessary, never sufficient. Generic discovery and result import remain
/// denied. Only the fixed #125 supervisor may check the rest of this scope.
pub fn research_review(action: Action, local: &[u8]) -> Result<(), Denial> {
    let component = Component::LoopMap;
    let reason = match action {
        Action::Invoke(None) | Action::Format
            if local.len() == 32
                && format!("{:x}", Sha256::digest(local))
                    == "bd94fcbff712d17a4c39bfdb4fd7791a413df3974c1588764186de8647c44533"
                && parse(include_str!("pose-tools.json")).is_some() =>
        {
            return Ok(());
        }
        Action::Invoke(_) => Reason::NoInvocationGrant,
        Action::Format => Reason::NoFormatGrant,
        Action::Bundle | Action::Download => Reason::NoRedistributionGrant,
    };
    Err(Denial {
        component,
        action,
        reason,
    })
}

pub fn reviewed_supervisor(bytes: &[u8]) -> bool {
    format!("{:x}", Sha256::digest(bytes))
        == "94a5f331b4d73cbabad9998057013f4d4b6ab2c2d1c3042a1a6e4e56d94773a6"
}

#[test]
fn admission_research_denies_unbound_operations() {
    assert!(!reviewed_supervisor(b"unreviewed"));
    for action in [
        Action::Invoke(None),
        Action::Invoke(Some("manual".into())),
        Action::Format,
        Action::Download,
        Action::Bundle,
    ] {
        assert!(research_review(action, &[0; 32]).is_err());
    }
}

/// Only return the exact scope usable by the caller. A path or a source
/// label cannot upgrade a pending decision. S4 must check before discovery.
pub fn authorize(component: Component, action: Action) -> Result<Scope, Denial> {
    static REVIEW: OnceLock<Option<Review>> = OnceLock::new();
    let review = REVIEW.get_or_init(|| parse(include_str!("pose-tools.json")));
    let deny = |reason| Denial {
        component,
        action: action.clone(),
        reason,
    };
    let row = review
        .as_ref()
        .and_then(|r| r.get(&component))
        .ok_or_else(|| deny(Reason::InvalidReview))?;
    match action {
        Action::Invoke(_) => Err(deny(Reason::NoInvocationGrant)),
        Action::Bundle | Action::Download => Err(deny(Reason::NoRedistributionGrant)),
        Action::Format => row.ok_or_else(|| deny(Reason::NoFormatGrant)),
    }
}

/// Import only the project-authored #118 manifest. The caller owns an isolated
/// fixture root with the generated blank rasters. A matching source tag alone
/// never grants rights to a different result or its images.
pub fn import_reviewed(
    bytes: &[u8],
    root: &Path,
    scale: ScalePolicy,
) -> Result<Reconstruction, Diagnostic> {
    let denied = |d| Diagnostic::new("$", Code::Admission(d));
    authorize(Component::Pensieve, Action::Format).map_err(denied)?;
    let unreviewed = || {
        denied(Denial {
            component: Component::Pensieve,
            action: Action::Format,
            reason: Reason::UnreviewedResult,
        })
    };
    if bytes != include_bytes!("fixture.json") {
        return Err(unreviewed());
    }
    let result = Reconstruction::from_json(bytes, root, scale)?;
    // #118 checks paths and dimensions. Restrict this additional grant to the
    // exact blank PNGs as well. Sizes come from the pinned manifest only.
    for image in &result.manifest().images {
        for raster in std::iter::once(&image.original).chain(&image.mask) {
            let mut expected = Cursor::new(Vec::new());
            image::GrayImage::new(raster.width, raster.height)
                .write_to(&mut expected, image::ImageFormat::Png)
                .map_err(|_| unreviewed())?;
            let mut actual = Vec::new();
            std::fs::File::open(root.join(&raster.path))
                .and_then(|f| f.take(expected.position() + 1).read_to_end(&mut actual))
                .map_err(|_| unreviewed())?;
            if actual != expected.into_inner() {
                return Err(unreviewed());
            }
        }
    }
    Ok(result)
}

#[test]
fn incomplete_or_self_approved_review_fails_closed() {
    let raw = include_str!("pose-tools.json");
    assert!(parse(raw).is_some());
    assert!(
        parse(&raw.replacen("\"source\":", "\"source\":\"duplicate\",\"source\":", 1)).is_none()
    );
    assert!(parse(&raw.replacen("\"invoke\": \"pending\"", "\"invoke\": \"denied\"", 1)).is_none());
    assert!(parse(&raw.replacen("3.11.1", "3.11.2", 1)).is_none());
    for (key, value) in [
        ("invoke", "approved"),
        ("format", "synthetic-v1"),
        ("bundle", "approved"),
        ("download", "approved"),
    ] {
        let mut data: serde_json::Value = serde_json::from_str(raw).unwrap();
        data[0]["actions"][key] = value.into();
        assert!(parse(&data.to_string()).is_none());
    }
    let mut data: Vec<serde_json::Value> = serde_json::from_str(raw).unwrap();
    data.pop();
    assert!(parse(&serde_json::to_string(&data).unwrap()).is_none());
    data.push(data[0].clone());
    assert!(parse(&serde_json::to_string(&data).unwrap()).is_none());
    assert!(parse(&raw.replace("internal-raster", "pending")).is_none());
}
