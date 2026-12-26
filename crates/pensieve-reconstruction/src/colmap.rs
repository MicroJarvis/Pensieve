//! Checks for the proposed #123 local dataset and build. These fingerprints
//! confer no rights. Invocation and native format admission are independent.
use crate::{
    Reconstruction, Scale, Source,
    admission::{self, Action, Component, Denial},
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

pub const VERSION: &str = "4.2.0";
pub const BANNER: &str = "COLMAP 4.2.0 (Commit Unknown on Unknown without GPU support)";
const BINARY: &str = "/opt/homebrew/Cellar/colmap/4.2.0_2/bin/colmap";
const HASH: &str = "fc961acaa4b317250a87f73b7e5e134d405a8acf1b652f73da68fbdb36f45056";
const VIEWS: &str = include_str!("colmap/views.sha256");
const LIBRARIES: &str = include_str!("colmap/libraries.sha256");

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Denied(Denial),
    Build,
    Dependency(PathBuf),
    Inputs,
    Empty,
    Mapping,
    Track,
    Projection,
    ReportedError,
    Quality,
}

fn entries(list: &'static str) -> impl Iterator<Item = (&'static str, &'static str)> {
    list.lines()
        .map(|line| line.split_once("  ").expect("embedded digest and path"))
}

fn matches(path: &Path, expected: &str) -> bool {
    let mut hash = Sha256::new();
    path.is_file()
        && fs::File::open(path)
            .and_then(|mut f| io::copy(&mut f, &mut hash))
            .is_ok()
        && format!("{:x}", hash.finalize()) == expected
}

fn dependencies(list: &'static str) -> Result<(), Error> {
    for (digest, path) in entries(list) {
        if !matches(Path::new(path), digest) {
            return Err(Error::Dependency(path.into()));
        }
    }
    Ok(())
}

/// The caller supplies the canonical executable chosen by #121. Even this
/// second check must not touch an executable before both grants are present.
pub fn check_build(executable: &Path) -> Result<(), Error> {
    for action in [Action::Invoke(Some(executable.into())), Action::Format] {
        admission::authorize(Component::Colmap, action).map_err(Error::Denied)?;
    }
    if executable != Path::new(BINARY) || !matches(executable, HASH) {
        return Err(Error::Build);
    }
    dependencies(LIBRARIES)
}

/// Only a flat exact set of regular files in a trusted immutable dataset.
pub fn check_inputs(root: &Path) -> Result<(), Error> {
    let images = root.join("images");
    if !fs::symlink_metadata(&images).is_ok_and(|m| m.is_dir())
        || fs::read_dir(&images).map_err(|_| Error::Inputs)?.count() != entries(VIEWS).count()
    {
        return Err(Error::Inputs);
    }
    for (digest, name) in entries(VIEWS) {
        let path = images.join(name);
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file()) || !matches(&path, digest) {
            return Err(Error::Inputs);
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
pub struct Metrics {
    pub registered: usize,
    pub points: usize,
    pub observations: usize,
    pub mean_px: f64,
    pub rms_px: f64,
    pub max_px: f64,
}

/// Recompute residuals from poses and measurements, including the per-track
/// mean written by the mapper. The v1 contract already checked every index.
pub fn measure(model: &Reconstruction) -> Result<Metrics, Error> {
    let data = model.manifest();
    if data.points.is_empty() {
        return Err(Error::Empty);
    }
    let [camera] = data.cameras.as_slice() else {
        return Err(Error::Mapping);
    };
    let c = &camera.calibration;
    if data.source != Source::Colmap
        || data.source_version != VERSION
        || data.scale != Scale::Unknown
        || c.model != "PINHOLE"
        || (c.width, c.height) != (800, 600)
        || c.parameters != [720., 720., 400., 300.]
    {
        return Err(Error::Mapping);
    }
    let mut names: BTreeSet<_> = entries(VIEWS)
        .map(|(_, name)| format!("images/{name}"))
        .collect();
    let mut views = BTreeMap::new();
    for image in &data.images {
        if image.mask.is_some() || !names.remove(&image.original.path) {
            return Err(Error::Mapping);
        }
        views.insert(image.id, &image.keypoints);
    }
    if !names.is_empty() {
        return Err(Error::Mapping);
    }
    let poses: BTreeMap<_, _> = data
        .frames
        .iter()
        .map(|f| {
            (
                f.image_id,
                f.world_to_camera
                    .pose()
                    .expect("validated pose")
                    .world_to_camera(),
            )
        })
        .collect();
    let mut registered = BTreeSet::new();
    let (mut sum, mut squared, mut max) = (0., 0., 0.0_f64);
    let mut count = 0;
    for point in &data.points {
        if point.observations.len() < 2 {
            return Err(Error::Track);
        }
        let mut track = 0.;
        for obs in &point.observations {
            let p = poses[&obs.image_id].transform_point3(point.xyz.into());
            if p.z <= 0. || !p.is_finite() {
                return Err(Error::Projection);
            }
            let [u, v] = views[&obs.image_id][obs.keypoint_index as usize];
            let error = (720. * (p.x / p.z) + 400. - u).hypot(720. * (p.y / p.z) + 300. - v);
            if !error.is_finite() {
                return Err(Error::Projection);
            }
            registered.insert(obs.image_id);
            max = max.max(error);
            track += error;
            squared += error * error;
            count += 1;
        }
        if (track / point.observations.len() as f64 - point.error_px).abs() > 1e-6 {
            return Err(Error::ReportedError);
        }
        sum += track;
    }
    if registered.len() != views.len() {
        return Err(Error::Track);
    }
    let rms = (squared / count as f64).sqrt();
    if rms > 1. || max > 4. {
        return Err(Error::Quality);
    }
    Ok(Metrics {
        registered: registered.len(),
        points: data.points.len(),
        observations: count,
        mean_px: sum / count as f64,
        rms_px: rms,
        max_px: max,
    })
}

#[test]
fn missing_dependency_is_fatal() {
    let path = "/missing/pensieve-123/lib.dylib";
    assert_eq!(
        dependencies("abc  /missing/pensieve-123/lib.dylib"),
        Err(Error::Dependency(path.into()))
    );
    assert_eq!(entries(LIBRARIES).count(), 321);
    assert_eq!(entries(VIEWS).count(), 8);
}
