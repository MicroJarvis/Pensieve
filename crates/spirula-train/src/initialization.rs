//! P5-F02 / S03 seed-point initialization. The source cloud is already in the
//! training coordinate frame. Configuration must already have macros resolved.
use nalgebra::Vector3;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_io::colmap::ColmapPoints3D;

use crate::seed_rng::SeedRng;
use crate::{seed_knn_distances, seed_knn_host_bytes};

pub const SEED_RNG_PROFILE: &str = "mt19937-libcpp-macos-f32-v1";

fn error(code: ErrorCode, field: &str, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}
fn overflow() -> DomainError {
    error(
        ErrorCode::ValueOutOfRange,
        "seed_bytes",
        "seed layout overflow",
    )
}

/// Allocation-free count/capacity and simultaneous payload admission. Complete
/// trainer lifecycle admission must separately include this stage and its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedLayout {
    pub source_count: usize,
    pub distinct_count: usize,
    pub count: usize,
    pub capacity: usize,
    pub color_coefficients: usize,
    pub retained_payload_bytes: u64,
    pub host_peak_bound_bytes: u64,
}

impl SeedLayout {
    /// Input must be an effective configuration. The query does not expand
    /// presets, allocate scene arrays, modify points, or open a GPU context.
    pub fn for_points(source_count: usize, config: &TrainConfig) -> Result<Self, DomainError> {
        validate(config)?;
        if source_count == 0 || source_count > i32::MAX as usize {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "points",
                "seed points must fit a nonempty i32 index range",
            ));
        }
        let cap = usize::try_from(config.cap_max).map_err(|_| overflow())?;
        // Reference casts after f32 multiply, not f64 and not integer fraction.
        let minimum = ((config.min_init_fraction.min(1.0) * config.cap_max as f32) as usize)
            .max(1)
            .min(cap);
        let count = if source_count > cap {
            cap
        } else {
            source_count.max(minimum)
        };
        let capacity = if config.preallocate_splat_tensors {
            count.max(cap)
        } else {
            count
        };
        let degree = config.sh_degree as usize;
        let coefficients = degree * (degree + 2) + config.sb_lobes as usize * 2;
        let floats = 14u64
            .checked_add(3 * coefficients as u64)
            .ok_or_else(overflow)?;
        let retained = (capacity as u64)
            .checked_mul(floats)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
        let distinct = source_count.min(count);
        let pick_bytes = (source_count.max(count) as u64)
            .checked_mul(size_of::<usize>() as u64)
            .ok_or_else(overflow)?;
        let peak = retained
            .checked_add(pick_bytes)
            .and_then(|bytes| bytes.checked_add(seed_knn_host_bytes(distinct).ok()?))
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(overflow)?;
        Ok(Self {
            source_count,
            distinct_count: distinct,
            count,
            capacity,
            color_coefficients: coefficients,
            retained_payload_bytes: retained,
            host_peak_bound_bytes: peak,
        })
    }
}

/// Native f32 storage, including zero-filled inactive capacity. WXYZ arrays are
/// a format boundary; common vectors/math use nalgebra. The early SH0 trainer
/// does not yet own the higher-color or preallocated model representation.
#[derive(Clone, Debug)]
pub struct SeedInitialization {
    pub layout: SeedLayout,
    pub means: Vec<Vector3<f32>>,
    pub quats_wxyz: Vec<[f32; 4]>,
    pub scales_log: Vec<Vector3<f32>>,
    pub opacities_logit: Vec<f32>,
    pub features_dc: Vec<Vector3<f32>>,
    /// Per-row higher SH coefficients then two float3 cells per SB lobe.
    pub features_sh: Vec<f32>,
    pub rng_draws: u64,
}

/// Reproduce the pinned CPU seed algorithm for equal resolved point/splat color
/// spaces. Mismatched spaces are explicitly rejected until the shared color
/// conversion owner is implemented; no RGB identity fallback is applied.
/// This API does not initialize from a trained splat PLY or generate random
/// source clouds. Those are distinct reference entry points.
pub fn initialize_seed_points(
    points: &ColmapPoints3D,
    config: &TrainConfig,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<SeedInitialization, DomainError> {
    cancel.check()?;
    let layout = SeedLayout::for_points(points.num(), config)?;
    if layout.host_peak_bound_bytes > max_host_bytes {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "seed_bytes",
            "seed initialization exceeds host payload budget",
        ));
    }
    for (i, point) in points.points.iter().enumerate() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        if point
            .xyz
            .iter()
            .any(|v| !v.is_finite() || !(*v as f32).is_finite())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "points",
                "seed coordinates must be finite representable f32",
            ));
        }
    }
    let mut rng = SeedRng::new();
    let mut pick = allocate::<usize>(layout.source_count.max(layout.count))?;
    if layout.source_count > layout.count {
        for i in 0..layout.source_count {
            if i % 1024 == 0 {
                cancel.check()?;
            }
            pick.push(i);
        }
        // Shuffle is O(n); cancellation is observed every 1024 source rows.
        rng.shuffle_cancellable(&mut pick, cancel)?;
        pick.truncate(layout.count);
    } else {
        for i in 0..layout.count {
            if i % 1024 == 0 {
                cancel.check()?;
            }
            pick.push(i % layout.source_count);
        }
    }
    let zero = Vector3::<f32>::zeros();
    let mut result = SeedInitialization {
        layout,
        means: zeroed(layout.capacity, zero, cancel)?,
        quats_wxyz: zeroed(layout.capacity, [0.0; 4], cancel)?,
        scales_log: zeroed(layout.capacity, zero, cancel)?,
        opacities_logit: zeroed(layout.capacity, 0.0, cancel)?,
        features_dc: zeroed(layout.capacity, zero, cancel)?,
        features_sh: zeroed(
            layout
                .capacity
                .checked_mul(layout.color_coefficients)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(overflow)?,
            0.0,
            cancel,
        )?,
        rng_draws: 0,
    };
    for (i, &source) in pick.iter().enumerate() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        result.means[i] = Vector3::from(points.points[source].xyz.map(|v| v as f32));
    }
    let distances = seed_knn_distances(
        &result.means[..layout.distinct_count],
        seed_knn_host_bytes(layout.distinct_count)?,
        cancel,
    )?;
    let scale_init = config.scale_init.unwrap_or(0.5);
    for i in 0..layout.count {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        let distance = distances[i % layout.distinct_count];
        if i >= layout.distinct_count {
            for axis in 0..3 {
                result.means[i][axis] =
                    (0.25 * distance).mul_add(rng.normal(), result.means[i][axis]);
            }
        }
        let scale = scale_init.mul_add(distance, 1e-8).ln();
        result.scales_log[i] = Vector3::repeat(scale);
    }
    let opacity = config.opacity_init.unwrap_or(0.1);
    let logit = (opacity / (1.0 - opacity)).ln();
    for i in 0..layout.count {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        let q = [rng.normal(), rng.normal(), rng.normal(), rng.normal()];
        let norm = q[3]
            .mul_add(q[3], q[2].mul_add(q[2], q[0].mul_add(q[0], q[1] * q[1])))
            .sqrt();
        result.quats_wxyz[i] = q.map(|v| v / norm.max(1e-12));
        result.opacities_logit[i] = logit;
    }
    // Preserve the reference's scalar-R comparison, including its gray/red
    // distinction. A conventional RGB-vector comparison is a different branch.
    let reference_r = points.points[pick[0]].rgb[0];
    let mut all_same = true;
    for (i, &source) in pick.iter().enumerate() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        if points.points[source].rgb.iter().any(|&v| v != reference_r) {
            all_same = false;
            break;
        }
    }
    for (i, &source) in pick.iter().enumerate() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        for axis in 0..3 {
            let color = if all_same {
                rng.uniform()
            } else {
                f32::from(points.points[source].rgb[axis]) / 255.0
            };
            result.features_dc[i][axis] = (color - 0.5) / 0.282_094_8_f32;
        }
    }
    let sh_coefficients = config.sh_degree as usize * (config.sh_degree as usize + 2);
    for i in 0..layout.count {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        for lobe in 0..config.sb_lobes as usize {
            let u = rng.uniform();
            let v = rng.uniform();
            let at = (i * layout.color_coefficients + sh_coefficients) * 3 + lobe * 6;
            result.features_sh[at + 3] = (1.0 - 2.0 * f64::from(u)).acos() as f32;
            result.features_sh[at + 4] = (2.0 * std::f64::consts::PI * f64::from(v)) as f32;
        }
    }
    result.rng_draws = rng.draws;
    for (i, value) in result
        .means
        .iter()
        .chain(&result.scales_log)
        .chain(&result.features_dc)
        .flat_map(|v| v.iter())
        .chain(result.quats_wxyz.iter().flatten())
        .chain(&result.opacities_logit)
        .chain(&result.features_sh)
        .enumerate()
    {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        if !value.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "seed",
                "seed initialization produced nonfinite values",
            ));
        }
    }
    cancel.check()?;
    Ok(result)
}

fn allocate<T>(count: usize) -> Result<Vec<T>, DomainError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "seed",
            "seed allocation failed",
        )
    })?;
    Ok(values)
}
fn zeroed<T: Clone>(count: usize, value: T, cancel: &CancelToken) -> Result<Vec<T>, DomainError> {
    let mut values = allocate(count)?;
    while values.len() < count {
        cancel.check()?;
        values.resize((values.len() + 1024).min(count), value.clone());
    }
    Ok(values)
}

fn validate(config: &TrainConfig) -> Result<(), DomainError> {
    if config.cap_max <= 0
        || !(0..=4).contains(&config.sh_degree)
        || !(0..=8).contains(&config.sb_lobes)
        || !config.min_init_fraction.is_finite()
        || config.min_init_fraction < 0.0
        || !config.scale_init.unwrap_or(0.5).is_finite()
        || config.scale_init.unwrap_or(0.5) < 0.0
        || !config.opacity_init.unwrap_or(0.1).is_finite()
        || !(0.0..1.0).contains(&config.opacity_init.unwrap_or(0.1))
        || config.opacity_init == Some(0.0)
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "seed_config",
            "invalid seed count, color basis, scale or opacity",
        ));
    }
    for name in [
        &config.image_color_gamut,
        &config.point_color_gamut,
        &config.splat_color_gamut,
    ] {
        if ![
            "",
            "none",
            "Rec.709",
            "ACES2065-1",
            "ACEScg",
            "Rec.2020",
            "AdobeRGB",
            "DCI-P3",
        ]
        .contains(&name.as_str())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "seed_color",
                "unknown seed color gamut",
            ));
        }
    }
    for name in [
        &config.image_color_transfer,
        &config.point_color_transfer,
        &config.splat_color_transfer,
    ] {
        if ![
            "",
            "none",
            "srgb",
            "srgb-clamped",
            "aces",
            "filmic",
            "uncharted2",
        ]
        .contains(&name.as_str())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "seed_color",
                "unknown seed color transfer",
            ));
        }
    }
    let unset = |s: &str| s.is_empty() || s == "none";
    let gamut = |s: &str| {
        if s == "Rec.709" || unset(s) {
            String::new()
        } else {
            s.to_owned()
        }
    };
    let image_gamut = gamut(&config.image_color_gamut);
    let resolved_gamut = |s: &str| {
        if unset(s) {
            image_gamut.clone()
        } else {
            gamut(s)
        }
    };
    let image_transfer = if unset(&config.image_color_transfer) {
        "srgb"
    } else {
        &config.image_color_transfer
    };
    let transfer = |s: &str| {
        if unset(s) {
            image_transfer.to_owned()
        } else {
            s.to_owned()
        }
    };
    let image_linear = config.image_color_is_linear.unwrap_or(false);
    if config.point_color_is_linear.unwrap_or(image_linear)
        != config.splat_color_is_linear.unwrap_or(image_linear)
        || resolved_gamut(&config.point_color_gamut) != resolved_gamut(&config.splat_color_gamut)
        || transfer(&config.point_color_transfer) != transfer(&config.splat_color_transfer)
    {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "seed_color",
            "point-to-splat color conversion is not implemented",
        ));
    }
    Ok(())
}
