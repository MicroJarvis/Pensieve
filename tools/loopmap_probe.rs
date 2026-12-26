//! #125 geometry control. Built separately, never a product import grant.
#![forbid(unsafe_code)]
use glam::{DMat3, DMat4, DQuat, DVec2, DVec3, UVec2};
use pensieve_io::colmap::import_linked;
use pensieve_reconstruction::{
    Calibration, Camera, CameraId, Frame, Image, ImageId, Manifest, Observation, PointId, Raster,
    Reconstruction, Scale, ScalePolicy, Source, SparsePoint, VERSION, WorldFrame, WorldToCamera,
    admission::{self, Action, Component},
};
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    io::{Read, Write},
    path::Path,
    process::ExitCode,
};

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

fn convert(
    input: Input,
    root: &Path,
    policy: ScalePolicy,
    mode: &str,
) -> Result<Reconstruction, String> {
    let research = matches!(mode, "personal" | "research-control");
    let Input {
        grid,
        views,
        tracks,
    } = input;
    if grid.min_element() == 0 || views.len() < 2 || tracks.is_empty() {
        return Err("empty geometry".into());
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
    let mut result = Manifest {
        version: VERSION,
        source: Source::LoopMap,
        source_version: if mode == "personal" {
            "loopmap-infer-1.0.0/551a64e4ec9ec6f1b6e22516589888ed719cee05/cpu/steps-8".into()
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
    let mut links = vec![Vec::new(); views.len()];
    let mut used = BTreeSet::new();
    for (i, track) in tracks.iter().enumerate() {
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
        let id = PointId(i as u64 + 1);
        let mut observations = Vec::new();
        let mut seen = BTreeSet::new();
        let mut squared = 0.;
        let mut baseline = false;
        for sample in track {
            let j = sample.view;
            if j >= views.len()
                || !seen.insert(j)
                || !sample.pixel.cmplt(grid).all()
                || !used.insert((j, sample.pixel.x, sample.pixel.y))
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
            // Hold the anchor world point fixed. Never re-unproject the
            // destination's depth to predict its own observation.
            let p = pose.world_to_camera().transform_point3(anchor.xyz);
            if !p.is_finite() || p.z <= 0. {
                return Err("behind camera".into());
            }
            let residual = (p.truncate() / p.z * k.focal() + k.center()).distance(xy);
            if !residual.is_finite() || residual > if research { 12. } else { 0.05 } {
                return Err("cross-view reprojection".into());
            }
            if sample.xyz.distance(anchor.xyz) > (if research { 0.25 } else { 1e-4 }) * p.z {
                return Err("inconsistent world point".into());
            }
            baseline |= pose.center().distance(center) > 1e-5 * p.z;
            squared += residual * residual;
            let image = &mut result.images[j];
            observations.push(Observation {
                image_id: image.id,
                keypoint_index: image
                    .keypoints
                    .len()
                    .try_into()
                    .map_err(|_| "too many keypoints")?,
            });
            image.keypoints.push(xy.to_array());
            links[j].push(Some(id));
        }
        if !baseline {
            return Err("zero baseline".into());
        }
        result.points.push(SparsePoint {
            id,
            xyz: anchor.xyz.to_array(),
            rgb: anchor.rgb,
            error_px: (squared / track.len() as f64).sqrt(),
            observations,
        });
    }
    if links.iter().any(Vec::is_empty) {
        return Err("unobserved view".into());
    }
    import_linked(result, links, root, policy).map_err(|e| e.to_string())
}

fn run() -> Result<Vec<u8>, String> {
    let args: Vec<_> = std::env::args_os().collect();
    let mode = args.get(1).and_then(|s| s.to_str());
    let mut stdin = std::io::stdin().lock();
    let policy = match mode {
        Some("personal") => {
            let mut local = [0; 32];
            stdin.read_exact(&mut local).map_err(|_| "permission")?;
            admission::research_review(Action::Format, &local).map_err(|_| "format")?;
            ScalePolicy::AllowUnknown
        }
        Some("synthetic") => ScalePolicy::AllowUnknown,
        // Only compiled in the synthetic test binary. It always emits
        // synthetic provenance, including when using the research limits.
        #[cfg(loopmap_controls)]
        Some("research-control") => ScalePolicy::AllowUnknown,
        Some("metric") => ScalePolicy::RequireMetric,
        _ => {
            admission::authorize(Component::LoopMap, Action::Format)
                .map_err(|e| format!("{:?}", e.reason))?;
            return Err("real results unsupported".into());
        }
    };
    let root = args.get(2).ok_or("missing root")?;
    let input = serde_json::from_reader(stdin.take(1024 * 1024)).map_err(|e| e.to_string())?;
    convert(input, Path::new(root), policy, mode.ok_or("missing mode")?)?
        .to_json()
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(bytes) => {
            std::io::stdout().write_all(&bytes).unwrap();
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}
