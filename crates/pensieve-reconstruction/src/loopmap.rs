//! Geometry for a verified LoopMap job. NPZ parsing, photo binding and
//! authorization of the concrete job remain the supervisor's responsibility.
//! Only the IO importer validates the graph, reverse links and raster files.
use crate::{
    Calibration, Camera, CameraId, Frame, Image, ImageId, Manifest, Observation, PointId, Raster,
    Scale, Source, SparsePoint, VERSION, WorldFrame, WorldToCamera,
    admission::{self, Action},
};
use glam::{DMat3, DMat4, DQuat, DVec2, DVec3, UVec2};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    grid: UVec2,
    views: Vec<View>,
    tracks: Vec<Vec<Sample>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct View {
    name: String,
    size: UVec2,
    // NPZ matrices are rows. glam constructors take columns.
    camera_to_world: [[f64; 4]; 4],
    intrinsics: [[f64; 3]; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    view: usize,
    pixel: UVec2,
    xyz: DVec3,
    rgb: [u8; 3],
}

fn camera(view: &View, first: bool, grid: UVec2) -> Result<(Calibration, WorldToCamera), String> {
    let m = DMat4::from_cols_array_2d(&view.camera_to_world).transpose();
    let r = DMat3::from_mat4(m);
    if !m.is_finite()
        || view.camera_to_world[3] != [0., 0., 0., 1.]
        || !(r.transpose() * r).abs_diff_eq(DMat3::IDENTITY, 1e-5)
        || (r.determinant() - 1.).abs() > 1e-5
        || (first && !m.abs_diff_eq(DMat4::IDENTITY, 1e-5))
    {
        return Err("invalid camera_to_world".into());
    }
    let q = DQuat::from_mat3(&r.transpose()).normalize();
    // q and -q are equivalent. Choose one sign for stable v1 captures.
    let q = if q.w < 0. { -q } else { q };
    let pose = WorldToCamera {
        rotation_wxyz: [q.w, q.x, q.y, q.z],
        translation: (q * -m.w_axis.truncate()).to_array(),
    };
    let [[fx, skew, cx], [yx, fy, cy], row] = view.intrinsics;
    if row != [0., 0., 1.]
        || skew != 0.
        || yx != 0.
        || fx <= 0.
        || fy <= 0.
        || DVec2::new(cx, cy) != grid.as_dvec2() * 0.5
    {
        return Err("invalid intrinsics".into());
    }
    let scale = view.size.as_dvec2() / grid.as_dvec2();
    Ok((
        Calibration {
            width: view.size.x,
            height: view.size.y,
            model: "PINHOLE".into(),
            parameters: vec![
                fx * scale.x,
                fy * scale.y,
                (cx + 0.5) * scale.x,
                (cy + 0.5) * scale.y,
            ],
        },
        pose,
    ))
}

pub const LOCAL_VERSION: &str = "loopmap-local/job-v1";

pub const VERSION_ID: &str =
    "loopmap-infer-1.0.0/551a64e4ec9ec6f1b6e22516589888ed719cee05/cpu/steps-8";

pub enum Profile<'a> {
    Personal(&'a [u8]),
    SyntheticFiveView,
    SyntheticExact,
    /// Same-job samples from an explicitly selected local solver. Unlike the
    /// fixed #125 plan, each track can cover a different subset of cameras.
    LocalJob,
}

#[derive(Debug, Serialize)]
pub struct Quality {
    pub held_out: usize,
    pub inliers: usize,
    pub inlier_rate: f64,
    pub pixel_outliers: usize,
    pub spatial_outliers: usize,
    pub both: usize,
    pub outliers: usize,
    pub outlier_rate: f64,
    pub median: f64,
    pub p95: f64,
    pub maximum: f64,
    pub relative_median: f64,
    pub relative_p95: f64,
    pub relative: f64,
}

struct Measurement {
    xy: DVec2,
    residual: f64,
    keep: bool,
    baseline: bool,
}

fn statistics(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let percentile = |percent: usize| {
        let rank = (values.len() - 1) * percent;
        let lo = rank / 100;
        let hi = rank.div_ceil(100);
        values[lo] + (values[hi] - values[lo]) * (rank % 100) as f64 / 100.
    };
    (percentile(50), percentile(95), values[values.len() - 1])
}

fn outlier(px: f64, relative: f64) -> bool {
    px > 12. || relative > 0.25
}

impl Quality {
    fn measure(pairs: &[(f64, f64)]) -> Result<Self, String> {
        let n = pairs.len();
        if n == 0
            || pairs
                .iter()
                .any(|&(p, s)| !p.is_finite() || !s.is_finite() || p < 0. || s < 0.)
        {
            return Err("invalid cross-view errors".into());
        }
        let pixel_outliers = pairs.iter().filter(|&&(p, _)| p > 12.).count();
        let spatial_outliers = pairs.iter().filter(|&&(_, s)| s > 0.25).count();
        let outliers = pairs.iter().filter(|&&(p, s)| outlier(p, s)).count();
        let (median, p95, maximum) = statistics(pairs.iter().map(|t| t.0).collect());
        let (relative_median, relative_p95, relative) =
            statistics(pairs.iter().map(|t| t.1).collect());
        Ok(Self {
            held_out: n,
            inliers: n - outliers,
            inlier_rate: (n - outliers) as f64 / n as f64,
            pixel_outliers,
            spatial_outliers,
            both: pixel_outliers + spatial_outliers - outliers,
            outliers,
            outlier_rate: outliers as f64 / n as f64,
            median,
            p95,
            maximum,
            relative_median,
            relative_p95,
            relative,
        })
    }

    fn check(&self) -> Result<(), String> {
        let mut failures = Vec::new();
        if self.median > 3. {
            failures.push("median");
        }
        if self.p95 > 8. {
            failures.push("p95");
        }
        // Compare integer counts, including equality, without multiplying a
        // possibly large count or rounding a fraction to a displayed percent.
        if self.outliers > self.held_out / 10 {
            failures.push("outlier_rate");
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(format!("quality rejection: {}", failures.join(", ")))
        }
    }
}

/// Unpublished until the IO adapter has validated both directions and decoded the photos.
pub struct Prepared {
    pub manifest: Manifest,
    pub links: Vec<Vec<Option<PointId>>>,
    pub quality: Quality,
}

pub fn prepare(bytes: &[u8], profile: Profile<'_>) -> Result<Prepared, String> {
    let research = matches!(profile, Profile::Personal(_) | Profile::SyntheticFiveView);
    let local = matches!(profile, Profile::LocalJob);
    if let Profile::Personal(local) = profile {
        admission::research_review(Action::Format, local).map_err(|_| "format")?;
    }
    let max_bytes = if local { 16 * 1024 * 1024 } else { 1024 * 1024 };
    let tolerance = if local { 0.01 } else { 0.001 };
    if bytes.len() > max_bytes {
        return Err("geometry limit".into());
    }
    let input: Input = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let Input {
        grid,
        views,
        tracks,
    } = input;
    if grid.min_element() == 0 || views.len() < 2 || tracks.is_empty() {
        return Err("empty geometry".into());
    }
    if local
        && (views.len() > 64
            || views
                .iter()
                .enumerate()
                .any(|(i, v)| v.name != format!("{i:03}.png") || v.size != grid))
    {
        return Err("invalid job photo binding".into());
    }
    if research
        && (grid != UVec2::new(384, 256)
            || views.len() != 5
            || tracks.len() != 116
            || tracks.iter().any(|track| track.len() != 5)
            || views
                .iter()
                .enumerate()
                .any(|(i, v)| v.name != format!("{i:03}.png") || v.size != grid))
    {
        return Err("unreviewed geometry".into());
    }
    if research {
        let order: Vec<_> = tracks[0].iter().map(|s| s.view).collect();
        if order != [0, 1, 2, 3, 4] && order != [2, 1, 0, 3, 4] {
            return Err("invalid physical anchor or slot order".into());
        }
    }
    let mut result = Manifest {
        version: VERSION,
        source: Source::LoopMap,
        source_version: if local {
            LOCAL_VERSION.into()
        } else if matches!(profile, Profile::Personal(_)) {
            VERSION_ID.into()
        } else {
            "synthetic-125/loopmap-infer-1.0.0/steps-8".into()
        },
        world_frame: WorldFrame::RightHandedXRightYDownZForward,
        scale: Scale::Unknown,
        images: Vec::new(),
        frames: Vec::new(),
        cameras: Vec::new(),
        points: Vec::new(),
    };
    for (i, view) in views.iter().enumerate() {
        let (calibration, world_to_camera) = camera(view, i == 0, grid)?;
        let id = (i + 1) as u64;
        result.cameras.push(Camera {
            id: CameraId(id),
            calibration,
        });
        result.frames.push(Frame {
            image_id: ImageId(id),
            camera_id: CameraId(id),
            world_to_camera,
        });
        result.images.push(Image {
            id: ImageId(id),
            original: Raster {
                path: format!("images/{}", view.name),
                width: view.size.x,
                height: view.size.y,
            },
            mask: None,
            keypoints: Vec::new(),
        });
    }
    // Validate *every* correspondence before deciding which observations to
    // publish. A bad endpoint cannot disappear behind a large pair residual.
    let mut pairs = Vec::new();
    let mut measured = Vec::new();
    let mut used = BTreeSet::new();
    for track in &tracks {
        if track.len() < 2 {
            return Err("missing cross-view observation".into());
        }
        let anchor = &track[0];
        let center = result
            .frames
            .get(anchor.view)
            .ok_or("invalid correspondence")?
            .world_to_camera
            .pose()
            .map_err(|e| e.to_string())?
            .center();
        let mut seen = BTreeSet::new();
        let mut values = Vec::new();
        for (index, sample) in track.iter().enumerate() {
            let j = sample.view;
            if j >= views.len()
                || !seen.insert(j)
                || !sample.pixel.cmplt(grid).all()
                || !used.insert((j, sample.pixel.x, sample.pixel.y))
                || !sample.xyz.is_finite()
                || (research && j != tracks[0][index].view)
            {
                return Err("invalid correspondence".into());
            }
            let pose = result.frames[j]
                .world_to_camera
                .pose()
                .map_err(|e| e.to_string())?;
            let k = result.cameras[j]
                .calibration
                .intrinsics()
                .map_err(|e| e.to_string())?;
            let xy = (sample.pixel.as_dvec2() + DVec2::splat(0.5)) * k.size().as_dvec2()
                / grid.as_dvec2();
            let project = |p: DVec3| (p.truncate() / p.z * k.focal() + k.center()).distance(xy);
            let own = pose.world_to_camera().transform_point3(sample.xyz);
            let p = pose.world_to_camera().transform_point3(anchor.xyz);
            if !p.is_finite() || p.z <= 0. || !own.is_finite() || own.z <= 0. {
                return Err("behind camera".into());
            }
            let px = project(p);
            let relative = sample.xyz.distance(anchor.xyz) / p.z;
            if !px.is_finite() || !relative.is_finite() || !project(own).is_finite() {
                return Err("invalid cross-view errors".into());
            }
            if (research || local) && project(own) > tolerance {
                return Err("inconsistent sample".into());
            }
            if !research && !local && px > 0.05 {
                return Err("cross-view reprojection".into());
            }
            if !research && !local && relative > 1e-4 {
                return Err("inconsistent world point".into());
            }
            if index > 0 {
                pairs.push((px, relative));
            }
            values.push(Measurement {
                xy,
                residual: px,
                keep: index == 0 || !outlier(px, relative),
                baseline: pose.center().distance(center) > 1e-5 * p.z,
            });
        }
        if !values.iter().any(|v| v.baseline) {
            return Err("zero baseline".into());
        }
        measured.push(values);
    }
    let quality = Quality::measure(&pairs)?;
    quality.check()?;
    let mut links = vec![Vec::new(); views.len()];
    for (i, (track, values)) in tracks.iter().zip(measured).enumerate() {
        // Keep stable point IDs, but never emit an anchor without a partner.
        if values.iter().skip(1).all(|v| !v.keep) {
            continue;
        }
        if !values.iter().any(|v| v.keep && v.baseline) {
            return Err("zero retained baseline".into());
        }
        let id = PointId(i as u64 + 1);
        let mut observations = Vec::new();
        let mut squared = 0.;
        for (sample, measurement) in track.iter().zip(values) {
            if !measurement.keep {
                continue;
            }
            let image = &mut result.images[sample.view];
            observations.push(Observation {
                image_id: image.id,
                keypoint_index: image
                    .keypoints
                    .len()
                    .try_into()
                    .map_err(|_| "too many keypoints")?,
            });
            image.keypoints.push(measurement.xy.to_array());
            links[sample.view].push(Some(id));
            squared += measurement.residual.powi(2);
        }
        result.points.push(SparsePoint {
            id,
            xyz: track[0].xyz.to_array(),
            rgb: track[0].rgb,
            error_px: (squared / observations.len() as f64).sqrt(),
            observations,
        });
    }
    if research && result.points.len() < 32 {
        return Err("insufficient retained support".into());
    }
    if links.iter().any(Vec::is_empty) {
        return Err("unobserved view".into());
    }
    Ok(Prepared {
        manifest: result,
        links,
        quality,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inclusive_limits_and_exact_union() {
        let mut pairs = vec![(3., 0.25); 100];
        pairs[95..].fill((8., 0.25));
        pairs[99] = (12., 0.25);
        assert!(Quality::measure(&pairs).unwrap().check().is_ok());
        assert_eq!(Quality::measure(&pairs).unwrap().outliers, 0);
        pairs[0..10].fill((3., 0.25_f64.next_up()));
        pairs[0] = (12_f64.next_up(), 0.26);
        let q = Quality::measure(&pairs).unwrap();
        assert_eq!(
            (
                q.pixel_outliers,
                q.spatial_outliers,
                q.both,
                q.outliers,
                q.inliers
            ),
            (1, 10, 1, 10, 90)
        );
        assert_eq!(q.outlier_rate, 0.1);
        assert!(q.check().is_ok());
        assert_eq!(
            Quality::measure(&pairs[..99]).unwrap().check().unwrap_err(),
            "quality rejection: outlier_rate"
        );
        pairs[10].1 = 0.26;
        assert!(Quality::measure(&pairs).unwrap().check().is_err());
        assert!(Quality::measure(&[]).is_err());
        assert!(Quality::measure(&[(f64::INFINITY, 0.)]).is_err());
        assert!(Quality::measure(&[(0., f64::NAN)]).is_err());
    }
}
