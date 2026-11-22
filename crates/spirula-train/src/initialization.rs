//! P5-F02 / S03 seed-point initialization. The source cloud is already in the
//! training coordinate frame. Configuration must already have macros resolved.
use nalgebra::Vector3;
use spirula_core::{
    CancelToken, ColorBasis, ContextKey, DomainError, ErrorCode, PointToSplatTransform,
    TrainConfig, TrainingColorSpaces, WorkingColorSpace,
};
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
    pub color_basis: ColorBasis,
    pub splat_color_space: WorkingColorSpace,
    pub color_coefficients: usize,
    pub retained_payload_bytes: u64,
    pub host_peak_bound_bytes: u64,
}

/// Growth-disabled q1 keeps `cap_max` / `preallocate_splat_tensors` in the
/// effective config digest, but does not materialize inactive spare rows.
/// Physical model/optimizer/packed length equals the initialized active count;
/// level-1 FPBO still block-pads cell storage via `ceil(N/256)`.
/// q0 and growth-enabled q1 keep the historical preallocate→cap contract.
pub fn growth_disabled_q1_uses_initialized_physical_rows(config: &TrainConfig) -> bool {
    config.quantization_level == 1 && config.refine_every == 0
}

impl SeedLayout {
    /// Input must be an effective configuration. The query does not expand
    /// presets, allocate scene arrays, modify points, or open a GPU context.
    pub fn for_points(source_count: usize, config: &TrainConfig) -> Result<Self, DomainError> {
        Self::for_point_capacity(
            source_count,
            config,
            config.cap_max.max(0) as usize,
            config.preallocate_splat_tensors
                && !growth_disabled_q1_uses_initialized_physical_rows(config),
        )
    }

    fn for_point_capacity(
        source_count: usize,
        config: &TrainConfig,
        cap: usize,
        preallocate: bool,
    ) -> Result<Self, DomainError> {
        let colors = validate(config)?;
        if source_count == 0 || source_count > i32::MAX as usize {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "points",
                "seed points must fit a nonempty i32 index range",
            ));
        }
        // Reference casts after f32 multiply, not f64 and not integer fraction.
        let minimum = ((config.min_init_fraction.min(1.0) * cap as f32) as usize)
            .max(1)
            .min(cap);
        let count = if source_count > cap {
            cap
        } else {
            source_count.max(minimum)
        };
        let distinct = source_count.min(count);
        let pick_bytes = (source_count.max(count) as u64)
            .checked_mul(size_of::<usize>() as u64)
            .ok_or_else(overflow)?;
        let scratch_bytes = pick_bytes
            .checked_add(seed_knn_host_bytes(distinct)?)
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(overflow)?;
        Self::from_counts(
            source_count,
            distinct,
            count,
            if preallocate { cap } else { count },
            config,
            colors,
            scratch_bytes,
        )
    }

    pub(crate) fn for_ply(
        ply_rows: usize,
        point_count: usize,
        config: &TrainConfig,
    ) -> Result<(Self, Option<Self>), DomainError> {
        let colors = validate(config)?;
        let cap = config.cap_max as usize;
        if ply_rows == 0 || ply_rows > i32::MAX as usize {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "init_ply",
                "initial PLY rows must fit a nonempty i32 index range",
            ));
        }
        let ply_count = ply_rows.min(cap);
        let pick_bytes = if ply_rows > cap {
            (ply_count as u64)
                .checked_mul(size_of::<usize>() as u64)
                .ok_or_else(overflow)?
        } else {
            0
        };
        let append = if config.init_ply_add_points && point_count > 0 && ply_count < cap {
            Some(Self::for_point_capacity(
                point_count,
                config,
                cap - ply_count,
                false,
            )?)
        } else {
            None
        };
        let source_count = ply_rows
            .checked_add(append.map_or(0, |layout| layout.source_count))
            .ok_or_else(overflow)?;
        let distinct = ply_count + append.map_or(0, |layout| layout.distinct_count);
        let count = ply_count + append.map_or(0, |layout| layout.count);
        let scratch_bytes = pick_bytes.max(append.map_or(0, |layout| layout.host_peak_bound_bytes));
        let capacity = if config.preallocate_splat_tensors
            && !growth_disabled_q1_uses_initialized_physical_rows(config)
        {
            cap
        } else {
            count
        };
        Ok((
            Self::from_counts(
                source_count,
                distinct,
                count,
                capacity,
                config,
                colors,
                scratch_bytes,
            )?,
            append,
        ))
    }

    fn from_counts(
        source_count: usize,
        distinct_count: usize,
        count: usize,
        capacity: usize,
        config: &TrainConfig,
        colors: TrainingColorSpaces,
        scratch_bytes: u64,
    ) -> Result<Self, DomainError> {
        let color_basis = ColorBasis::try_new(config.sh_degree as u32, config.sb_lobes as u32)?;
        let coefficients = color_basis.row_cells();
        let floats = 14u64
            .checked_add(3 * coefficients as u64)
            .ok_or_else(overflow)?;
        let retained = (capacity as u64)
            .checked_mul(floats)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
        let peak = retained.checked_add(scratch_bytes).ok_or_else(overflow)?;
        Ok(Self {
            source_count,
            distinct_count,
            count,
            capacity,
            color_basis,
            splat_color_space: colors.splat,
            color_coefficients: coefficients,
            retained_payload_bytes: retained,
            host_peak_bound_bytes: peak,
        })
    }
}

pub(crate) fn pick_ply_rows(
    opacities: &[f32],
    count: usize,
    cancel: &CancelToken,
) -> Result<Vec<usize>, DomainError> {
    if opacities.len() <= count {
        return Ok(Vec::new());
    }
    let mut rows = allocate(count)?;
    if rows.capacity() != count {
        return Err(error(
            ErrorCode::AllocationFailed,
            "init_ply",
            "PLY selection capacity differs from the admitted size",
        ));
    }
    for row in 0..count {
        if row.is_multiple_of(1024) {
            cancel.check()?;
        }
        rows.push(row);
    }
    let lighter_child = |heap: &[usize], parent: usize| {
        let left = parent * 2 + 1;
        let right = left + 1;
        if left >= heap.len() {
            None
        } else if right < heap.len() && opacities[heap[right]] < opacities[heap[left]] {
            Some(right)
        } else {
            Some(left)
        }
    };
    let sift_down = |heap: &mut [usize], mut parent: usize| {
        while let Some(child) = lighter_child(heap, parent) {
            if opacities[heap[child]] > opacities[heap[parent]] {
                break;
            }
            heap.swap(parent, child);
            parent = child;
        }
    };
    let sift_up = |heap: &mut [usize], mut child: usize| {
        while child > 0 {
            let parent = (child - 1) / 2;
            if opacities[heap[parent]] <= opacities[heap[child]] {
                break;
            }
            heap.swap(parent, child);
            child = parent;
        }
    };
    let paired_prefix = if count.is_multiple_of(2) {
        count - 1
    } else {
        count
    };
    for parent in (0..paired_prefix / 2).rev() {
        if parent.is_multiple_of(1024) {
            cancel.check()?;
        }
        sift_down(&mut rows[..paired_prefix], parent);
    }
    sift_up(&mut rows, count - 1);
    for row in count..opacities.len() {
        if row.is_multiple_of(1024) {
            cancel.check()?;
        }
        if opacities[row] > opacities[rows[0]] {
            rows[0] = row;
            sift_down(&mut rows, 0);
        }
    }
    for last in (1..count).rev() {
        if last.is_multiple_of(1024) {
            cancel.check()?;
        }
        let root = rows[0];
        let mut hole = 0;
        while let Some(child) = lighter_child(&rows[..=last], hole) {
            rows[hole] = rows[child];
            hole = child;
        }
        if hole != last {
            rows[hole] = rows[last];
            sift_up(&mut rows[..last], hole);
        }
        rows[last] = root;
    }
    cancel.check()?;
    Ok(rows)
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

impl SeedInitialization {
    pub(crate) fn zeroed(layout: SeedLayout, cancel: &CancelToken) -> Result<Self, DomainError> {
        let zero = Vector3::zeros();
        let color_len = layout
            .capacity
            .checked_mul(layout.color_basis.row_floats())
            .ok_or_else(overflow)?;
        Ok(Self {
            layout,
            means: zeroed(layout.capacity, zero, cancel)?,
            quats_wxyz: zeroed(layout.capacity, [0.0; 4], cancel)?,
            scales_log: zeroed(layout.capacity, zero, cancel)?,
            opacities_logit: zeroed(layout.capacity, 0.0, cancel)?,
            features_dc: zeroed(layout.capacity, zero, cancel)?,
            features_sh: zeroed(color_len, 0.0, cancel)?,
            rng_draws: 0,
        })
    }
}

/// Reproduce the pinned CPU seed algorithm, including point→splat conversion
/// through the shared color owner. Storage encoding and output tone curves
/// remain independent; equal curves skip the clipped tone roundtrip.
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
    initialize_seed_points_with_layout(points, config, layout, max_host_bytes, cancel)
}

pub(crate) fn initialize_seed_points_with_layout(
    points: &ColmapPoints3D,
    config: &TrainConfig,
    layout: SeedLayout,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<SeedInitialization, DomainError> {
    cancel.check()?;
    if layout.host_peak_bound_bytes > max_host_bytes {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "seed_bytes",
            "seed initialization exceeds host payload budget",
        ));
    }
    let to_splat = PointToSplatTransform::from_config(config)?;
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
    let mut result = SeedInitialization::zeroed(layout, cancel)?;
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
        let color = Vector3::from_fn(|axis, _| {
            if all_same {
                rng.uniform()
            } else {
                f32::from(points.points[source].rgb[axis]) / 255.0
            }
        });
        result.features_dc[i] = to_splat
            .apply(color)?
            .map(|value| (value - 0.5) / 0.282_094_8_f32);
    }
    let sh_coefficients = layout.color_basis.sh_cells();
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

fn validate(config: &TrainConfig) -> Result<TrainingColorSpaces, DomainError> {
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
    TrainingColorSpaces::resolve(config)
}
