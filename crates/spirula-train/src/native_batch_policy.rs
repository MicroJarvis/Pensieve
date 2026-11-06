//! TrainerCore's non-warp pinhole batch query for the native owner and bridge;
//! neither a new sampler nor a historical TrainPlan estimator.
use nalgebra::Vector3;
use spirula_core::{CameraModel, CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_io::ParsedDataset;

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("batch policy error")
        .with_context(ContextKey::Field, "native_batch_policy")
        .expect("field")
}

struct Camera {
    z: Vector3<f32>,
    t: Vector3<f32>,
    cos_max: f32,
}

#[cfg(test)]
thread_local! {
    static CANCEL_AFTER_CHECKS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn check_cancel(cancel: &CancelToken) -> Result<(), DomainError> {
    #[cfg(test)]
    CANCEL_AFTER_CHECKS.with(|left| {
        if let Some(n) = left.get() {
            left.set(n.checked_sub(1));
            if n == 0 {
                cancel.request(spirula_core::CancelReason::User);
            }
        }
    });
    cancel.check()
}

fn sample_count(points: usize) -> usize {
    points.div_ceil((points / 20_000).max(1))
}

fn scratch_bytes(dataset: &ParsedDataset) -> Result<u64, DomainError> {
    let cams = (dataset.split.train.len() as u64).checked_mul(std::mem::size_of::<Camera>() as u64);
    cams.and_then(|n| n.checked_add((sample_count(dataset.points.num()) as u64).checked_mul(4)?))
        .ok_or_else(|| error(ErrorCode::AllocationFailed, "frustum scratch overflow"))
}

fn reserve<T>(n: usize) -> Result<Vec<T>, DomainError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "frustum scratch allocation failed",
        )
    })?;
    if v.capacity() != n {
        return Err(error(
            ErrorCode::AllocationFailed,
            "frustum capacity exceeds admission",
        ));
    }
    Ok(v)
}

fn estimate_views(
    dataset: &ParsedDataset,
    quantile: f32,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<f32, DomainError> {
    check_cancel(cancel)?;
    if dataset.points.num() == 0 || dataset.split.train.is_empty() {
        return Ok(0.0);
    }
    if scratch_bytes(dataset)? > max_host_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "frustum scratch exceeds host budget",
        ));
    }
    let mut cameras = reserve(dataset.split.train.len())?;
    for (j, &index) in dataset.split.train.iter().enumerate() {
        if j.is_multiple_of(256) {
            check_cancel(cancel)?;
        }
        let f = dataset.frames.get(index).ok_or_else(|| {
            error(
                ErrorCode::InvalidArgument,
                "train camera index out of range",
            )
        })?;
        if f.model != CameraModel::Pinhole {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "frustum estimator admits pinhole cameras only",
            ));
        }
        let m = f.c2w.map(|x| x as f32);
        if m.iter().any(|x| !x.is_finite())
            || f.width == 0
            || f.height == 0
            || f.intrins.iter().any(|x| !x.is_finite())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "nonfinite/unrepresentable camera",
            ));
        }
        let hx = 0.5 * f.width as f32 / f.intrins[0].max(1e-6);
        let hy = 0.5 * f.height as f32 / f.intrins[1].max(1e-6);
        let diag = Vector3::new(hx, hy, 0.0).norm();
        let cos_max = diag.atan().cos();
        cameras.push(Camera {
            z: Vector3::new(m[2], m[6], m[10]),
            t: Vector3::new(m[3], m[7], m[11]),
            cos_max,
        });
    }
    let mut counts = reserve(sample_count(dataset.points.num()))?;
    let stride = (dataset.points.num() / 20_000).max(1);
    let mut visits = 0usize;
    for point in dataset.points.points.iter().step_by(stride) {
        let xyz = Vector3::from(point.xyz.map(|x| x as f32));
        if xyz.iter().any(|x| !x.is_finite()) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "nonfinite/unrepresentable sampled seed point",
            ));
        }
        let mut n = 0i32;
        for c in &cameras {
            if visits.is_multiple_of(256) {
                check_cancel(cancel)?;
            }
            visits = (visits + 1) & 255;
            let delta = xyz - c.t;
            let cz = -c.z.dot(&delta);
            if cz > 0.0 && cz >= c.cos_max * delta.norm() {
                n += 1;
            }
        }
        counts.push(n);
    }
    check_cancel(cancel)?;
    let k = ((quantile as f64 * counts.len() as f64)
        .max(0.0)
        .min((counts.len() - 1) as f64)) as usize;
    let value = *counts.select_nth_unstable(k).1 as f32;
    check_cancel(cancel)?;
    Ok(value)
}

/// Resolve TrainerCore's setup batch rule for the native pinhole profile.
/// Scratch is released before returning. This query does not admit the rest of
/// TrainConfig or allocate a model/sampler; the owner performs that admission.
pub fn resolve_native_train_batch_size(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<usize, DomainError> {
    check_cancel(cancel)?;
    let count = dataset.split.train.len();
    if count == 0 || count > i32::MAX as usize {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "train count outside native i32 range",
        ));
    }
    if !config.min_renders_per_refine.is_finite() || !config.render_quantile.is_finite() {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "batch controls must be finite",
        ));
    }
    let mut batch =
        ((count as f64 / f64::from(config.max_batch_per_epoch.max(1))).max(1.0) + 0.5) as usize;
    if config.min_renders_per_refine > 0.0 {
        let views = estimate_views(dataset, config.render_quantile, max_host_bytes, cancel)?;
        let per_round = f64::from(config.refine_every.max(1)) * f64::from(views.max(1.0));
        let need = (f64::from(config.min_renders_per_refine) * count as f64 / per_round).ceil();
        // C++ converts bs_need to int even without an active cap. Reject its
        // undefined cast domain explicitly, before initialization or sampler IO.
        if need > i32::MAX as f64 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "render-floor batch exceeds native i32 range",
            ));
        }
        if config.max_train_batch_size > 0 {
            batch = batch
                .max(need as usize)
                .min(config.max_train_batch_size as usize)
                .max(1);
        }
    }
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use spirula_io::colmap::ColmapPoint3D;
    use spirula_io::{ColmapLoadConfig, load_colmap_dataset};
    use std::path::PathBuf;

    fn dataset() -> ParsedDataset {
        load_colmap_dataset(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap"),
            &ColmapLoadConfig::default(),
            None,
        )
        .unwrap()
    }
    fn captured(v: &Value) -> ParsedDataset {
        let mut ds = dataset();
        let f = ds.frames[0].clone();
        ds.frames.clear();
        for i in 0..v["widths"].as_array().unwrap().len() {
            let mut f = f.clone();
            f.width = v["widths"][i].as_u64().unwrap() as u32;
            f.height = v["heights"][i].as_u64().unwrap() as u32;
            f.c2w = std::array::from_fn(|j| v["c2w"][12 * i + j].as_f64().unwrap());
            f.intrins = std::array::from_fn(|j| v["intrins"][4 * i + j].as_f64().unwrap() as f32);
            ds.frames.push(f);
        }
        ds.split.train = v["train"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .collect();
        ds.points.points = v["xyz"]
            .as_array()
            .unwrap()
            .chunks(3)
            .map(|p| ColmapPoint3D {
                point3d_id: 0,
                xyz: std::array::from_fn(|i| p[i].as_f64().unwrap()),
                rgb: [50, 100, 150],
                error: 0.0,
                track: vec![],
            })
            .collect();
        if v["alternating_visibility"].as_bool() == Some(true) {
            ds.points.points = (0..v["point_count"].as_u64().unwrap())
                .map(|i| ColmapPoint3D {
                    point3d_id: i,
                    xyz: [0.0, 0.0, if i % 2 == 0 { -4.0 } else { 4.0 }],
                    rgb: [50, 100, 150],
                    error: 0.0,
                    track: vec![],
                })
                .collect();
        }
        ds
    }
    #[test]
    fn matches_actual_private_estimator_and_exact_setup_policy() {
        let v: Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-render-batch.json"
        ))
        .unwrap();
        for data in v["capture"]["datasets"].as_array().unwrap() {
            let ds = captured(data);
            for (i, expected) in data["point_views"].as_array().unwrap().iter().enumerate() {
                let mut one = ds.clone();
                one.points.points = vec![ds.points.points[i].clone()];
                assert_eq!(
                    estimate_views(&one, 0.0, u64::MAX, &CancelToken::new()).unwrap(),
                    expected.as_f64().unwrap() as f32,
                    "point {i}"
                );
            }
            for c in data["cases"].as_array().unwrap() {
                let config = TrainConfig {
                    max_batch_per_epoch: c["max_batch_per_epoch"].as_i64().unwrap() as i32,
                    min_renders_per_refine: c["min_renders_per_refine"].as_f64().unwrap() as f32,
                    render_quantile: c["render_quantile"].as_f64().unwrap() as f32,
                    max_train_batch_size: c["max_train_batch_size"].as_i64().unwrap() as i32,
                    refine_every: c["refine_every"].as_i64().unwrap() as i32,
                    ..Default::default()
                };
                let cancel = CancelToken::new();
                assert_eq!(
                    estimate_views(&ds, config.render_quantile, u64::MAX, &cancel).unwrap(),
                    c["views"].as_f64().unwrap() as f32
                );
                assert_eq!(
                    resolve_native_train_batch_size(&ds, &config, u64::MAX, &cancel).unwrap(),
                    c["policy"]["batch"].as_u64().unwrap() as usize
                );
            }
        }
    }
    #[test]
    fn budget_cancellation_and_invalid_inputs_fail_before_owner_allocation() {
        let mut ds = dataset();
        let c = TrainConfig {
            min_renders_per_refine: 1.0,
            max_train_batch_size: 4,
            ..Default::default()
        };
        let bound = scratch_bytes(&ds).unwrap();
        let cancel = CancelToken::new();
        assert!(resolve_native_train_batch_size(&ds, &c, bound, &cancel).is_ok());
        assert_eq!(
            resolve_native_train_batch_size(&ds, &c, bound - 1, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            resolve_native_train_batch_size(&ds, &c, bound, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        let cancel = CancelToken::new();
        ds.points.points[0].xyz[0] = f64::MAX;
        assert_eq!(
            resolve_native_train_batch_size(&ds, &c, bound, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
        let mut ds = dataset();
        ds.points.points = vec![ds.points.points[0].clone(); 40_000];
        let before = ds.clone();
        let token = CancelToken::new();
        CANCEL_AFTER_CHECKS.with(|n| n.set(Some(4)));
        let result = resolve_native_train_batch_size(&ds, &c, u64::MAX, &token);
        CANCEL_AFTER_CHECKS.with(|n| n.set(None));
        assert_eq!(result.unwrap_err().code(), ErrorCode::Canceled);
        assert_eq!(ds, before);
        assert!(resolve_native_train_batch_size(&ds, &c, u64::MAX, &CancelToken::new()).is_ok());
        for bad in [
            TrainConfig {
                min_renders_per_refine: f32::MAX,
                ..c.clone()
            },
            TrainConfig {
                render_quantile: f32::NAN,
                ..c.clone()
            },
        ] {
            assert_eq!(
                resolve_native_train_batch_size(&ds, &bad, u64::MAX, &CancelToken::new())
                    .unwrap_err()
                    .code(),
                ErrorCode::ValueOutOfRange
            );
        }
        assert_eq!(sample_count(39_999), 39_999);
        assert_eq!(sample_count(40_000), 20_000);
        assert_eq!(sample_count(60_001), 20_001);
    }
    #[test]
    fn frustum_pressure_is_bounded_with_many_cameras_and_maximum_sample_count() {
        let mut ds = dataset();
        let mut f = ds.frames[0].clone();
        f.c2w = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        f.intrins = [8.0, 8.0, 4.0, 4.0];
        f.width = 8;
        f.height = 8;
        ds.frames = vec![f; 129];
        ds.split.train = (0..129).collect();
        let mut p = ds.points.points[0].clone();
        p.xyz = [0.0, 0.0, -4.0];
        ds.points.points = vec![p; 39_999];
        let bound = scratch_bytes(&ds).unwrap();
        let start = std::time::Instant::now();
        assert_eq!(
            estimate_views(&ds, 0.1, bound, &CancelToken::new()).unwrap(),
            129.0
        );
        eprintln!(
            "frustum P39999/N129: bound={bound} B, duration={:?}",
            start.elapsed()
        );
    }
}
