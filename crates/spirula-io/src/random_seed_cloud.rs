//! Random seed initialization from the pinned `TrainerCore.cpp` and `RandomPoints.cpp`.
//!
//! The Apple libc++ draws share one MT19937-64 stream. Camera principal
//! axes follow the reference's cyclic Givens sweeps and eigenvalue ordering.

use nalgebra::{Matrix2, Matrix2x3, Matrix3x2, Rotation2};
use spirula_core::{
    CancelToken, CenterMode, ContextKey, DomainError, ErrorCode, Mat3, TrainConfig, Vec3,
    scene_center,
};

use crate::colmap::{ColmapPoint3D, ColmapPoints3D, ParsedDataset};
use crate::native_uniform_schedule::Mt64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Distribution {
    Isotropic,
    Anisotropic,
    Ellipsoid,
    Box,
}

fn error(code: ErrorCode, field: &str, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("random seed error")
        .with_context(ContextKey::Field, field)
        .expect("random seed field")
}

fn budget_error() -> DomainError {
    error(
        ErrorCode::AllocationFailed,
        "random_init",
        "random seed cloud exceeds the incremental host memory budget",
    )
}

fn reserve<T>(count: usize) -> Result<Vec<T>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| budget_error())?;
    if out.capacity() != count {
        return Err(budget_error());
    }
    Ok(out)
}

fn point_count(config: &TrainConfig) -> Result<usize, DomainError> {
    let rounded = (f64::from(config.random_init_fraction) * f64::from(config.cap_max)).round();
    let min = i64::MIN as f64;
    let invalid_count = || {
        error(
            ErrorCode::ValueOutOfRange,
            "random_init_fraction",
            "random seed count is outside the supported integer range",
        )
    };
    if !(min..-min).contains(&rounded) {
        return Err(invalid_count());
    }
    usize::try_from((rounded as i64).max(1)).map_err(|_| invalid_count())
}

fn training_cameras(
    dataset: &ParsedDataset,
    count: usize,
    cancel: &CancelToken,
) -> Result<Vec<[f64; 12]>, DomainError> {
    let mut cameras = reserve(count)?;
    let mut train = dataset.split.train.iter().copied().peekable();
    let mut validation = dataset.split.validation.iter().copied().peekable();
    let mut previous = None;
    while let Some(index) = match (train.peek(), validation.peek()) {
        (Some(train_index), Some(validation_index)) if train_index <= validation_index => {
            train.next()
        }
        (_, Some(_)) => validation.next(),
        _ => train.next(),
    } {
        if cameras.len().is_multiple_of(256) {
            cancel.check()?;
        }
        let frame = dataset
            .frames
            .get(index)
            .filter(|_| previous.is_none_or(|last| last < index))
            .ok_or_else(|| {
                error(
                    ErrorCode::IntegrityMismatch,
                    "train_split",
                    "random seed cameras require ordered, disjoint, in-range split indices",
                )
            })?;
        previous = Some(index);
        let pose = frame.c2w.map(|value| f64::from(value as f32));
        if pose.iter().any(|value| !value.is_finite()) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "c2w",
                "random seed camera pose is not finite in reference precision",
            ));
        }
        cameras.push(pose);
    }
    Ok(cameras)
}

fn rotate_columns(matrix: &mut Mat3, first: usize, second: usize, rotation: &Rotation2<f64>) {
    let columns = Matrix3x2::from_columns(&[
        matrix.column(first).into_owned(),
        matrix.column(second).into_owned(),
    ]) * rotation.matrix().transpose();
    matrix.set_column(first, &columns.column(0));
    matrix.set_column(second, &columns.column(1));
}

fn principal_axes(mut moment: Mat3) -> (Vec3, Mat3) {
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    let mut basis = Mat3::identity();
    let tolerance = 1e-30 * moment.norm_squared();
    for sweep in 0..50 {
        let off_diagonal_squared = PAIRS.into_iter().fold(0.0, |sum, pair| {
            let value = moment[pair];
            value.mul_add(value, sum)
        });
        if off_diagonal_squared <= tolerance {
            break;
        }
        let threshold = if sweep < 3 {
            0.2 * off_diagonal_squared / 9.0
        } else {
            0.0
        };
        for (first, second) in PAIRS {
            let off = moment[(first, second)];
            if off * off <= threshold * threshold {
                continue;
            }
            let theta = 0.5 * (moment[(second, second)] - moment[(first, first)]) / off;
            let tangent = (if theta >= 0.0 { 1.0 } else { -1.0 })
                / (theta.abs() + (theta * theta + 1.0).sqrt());
            let cosine = (tangent * tangent + 1.0).sqrt().recip();
            let sine = tangent * cosine;
            let rotation =
                Rotation2::from_matrix_unchecked(Matrix2::new(cosine, -sine, sine, cosine));
            rotate_columns(&mut moment, first, second, &rotation);
            let rows = rotation.matrix()
                * Matrix2x3::from_rows(&[
                    moment.row(first).into_owned(),
                    moment.row(second).into_owned(),
                ]);
            moment.set_row(first, &rows.row(0));
            moment.set_row(second, &rows.row(1));
            rotate_columns(&mut basis, first, second, &rotation);
        }
    }
    let values = moment.diagonal();
    let mut order = [0, 1, 2];
    order.sort_unstable_by(|left, right| {
        values[*right]
            .partial_cmp(&values[*left])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.cmp(right))
    });
    let axes = order.map(|index| basis.column(index).into_owned());
    (
        Vec3::from(order.map(|index| values[index])),
        Mat3::from_columns(&axes),
    )
}

fn median_squared(
    scratch: &mut Vec<f64>,
    cameras: &[[f64; 12]],
    measurement: impl Fn(&[f64; 12]) -> f64,
    cancel: &CancelToken,
) -> Result<f64, DomainError> {
    scratch.clear();
    for (index, camera) in cameras.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        scratch.push(measurement(camera));
    }
    let middle = scratch.len() / 2;
    let odd = !scratch.len().is_multiple_of(2);
    let (lower, upper_median, _) = scratch.select_nth_unstable_by(middle, f64::total_cmp);
    let result = if odd {
        *upper_median
    } else {
        let lower_median = lower.iter().copied().fold(0.0, f64::max);
        0.5 * (lower_median + *upper_median)
    };
    cancel.check()?;
    Ok(result)
}

fn squared_norm(value: Vec3) -> f64 {
    value[2].mul_add(value[2], value[1].mul_add(value[1], value[0] * value[0]))
}

fn fit(
    cameras: &[[f64; 12]],
    mode: CenterMode,
    distribution: Distribution,
    median: bool,
    scale: f64,
    cancel: &CancelToken,
) -> Result<(Vec3, Mat3, Vec3), DomainError> {
    let center = scene_center(mode, cameras, &[])?;
    cancel.check()?;
    let offset = |camera: &[f64; 12]| Vec3::new(camera[3], camera[7], camera[11]) - center;
    let mut moment = Mat3::zeros();
    for (index, camera) in cameras.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let delta = offset(camera);
        for row in 0..3 {
            for column in 0..3 {
                moment[(row, column)] = delta[row].mul_add(delta[column], moment[(row, column)]);
            }
        }
    }
    moment /= cameras.len() as f64;
    if moment.iter().any(|value| !value.is_finite()) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "random_init_spread",
            "camera second moment is nonfinite",
        ));
    }
    let isotropic = distribution == Distribution::Isotropic;
    let trace = moment.trace();
    let (mut variance, axes) = principal_axes(moment);
    if median {
        let mut scratch = reserve(cameras.len())?;
        if isotropic {
            let iso = median_squared(
                &mut scratch,
                cameras,
                |camera| squared_norm(offset(camera)),
                cancel,
            )?;
            variance.fill(iso / 3.0);
        } else {
            for (index, axis) in axes.column_iter().enumerate() {
                variance[index] = median_squared(
                    &mut scratch,
                    cameras,
                    |camera| {
                        let delta = offset(camera);
                        let projection = delta[2]
                            .mul_add(axis[2], delta[1].mul_add(axis[1], delta[0] * axis[0]));
                        projection * projection
                    },
                    cancel,
                )?;
            }
        }
    } else if isotropic {
        variance.fill(trace / 3.0);
    } else {
        variance = variance.map(|value| value.max(0.0));
    }
    let sigma = variance.map(|value| scale * value.sqrt());
    if sigma[0] <= 0.0 || sigma.iter().any(|value| !value.is_finite()) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "random_init_spread",
            "training cameras have no usable spread about the random seed center",
        ));
    }
    let extent = sigma
        * match distribution {
            Distribution::Box => 3.0_f64.sqrt(),
            Distribution::Ellipsoid => 5.0_f64.sqrt(),
            Distribution::Isotropic | Distribution::Anisotropic => 1.0,
        };
    Ok((center, axes, extent))
}

fn uniform(rng: &mut Mt64) -> Result<f64, DomainError> {
    const MT_RANGE: f64 = 18_446_744_073_709_551_616.0;
    Ok(rng.next()? as f64 / MT_RANGE)
}

fn signed_uniform(rng: &mut Mt64) -> Result<f64, DomainError> {
    Ok(uniform(rng)?.mul_add(2.0, -1.0))
}

fn normal(
    rng: &mut Mt64,
    spare: &mut Option<f64>,
    cancel: &CancelToken,
) -> Result<f64, DomainError> {
    if let Some(value) = spare.take() {
        return Ok(value);
    }
    loop {
        cancel.check()?;
        let first = signed_uniform(rng)?;
        let second = signed_uniform(rng)?;
        let radius_squared = first.mul_add(first, second * second);
        if radius_squared > 1.0 || radius_squared == 0.0 {
            continue;
        }
        let factor = (-2.0 * radius_squared.ln() / radius_squared).sqrt();
        *spare = Some(second * factor + 0.0);
        return Ok(first * factor + 0.0);
    }
}

/// Generate points for an already-scaled dataset, in the training frame.
///
/// The camera fit uses the parser's train selection before its validation
/// holdout. The budget covers peak incremental heap payload, including the
/// camera copy, center solver scratch and cloud, with the input still live.
/// The caller selects the seed source and applies `relative_scale`.
pub fn random_seed_cloud(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<ColmapPoints3D, DomainError> {
    cancel.check()?;
    let distribution = match config.random_init_distribution.as_str() {
        "isotropic-gaussian" => Distribution::Isotropic,
        "anisotropic-gaussian" => Distribution::Anisotropic,
        "ellipsoid" => Distribution::Ellipsoid,
        "box" => Distribution::Box,
        _ => {
            return Err(error(
                ErrorCode::InvalidArgument,
                "random_init_distribution",
                "unknown random seed distribution",
            ));
        }
    };
    let mode = match config.random_init_center.as_str() {
        "camera-median" => CenterMode::CameraMedian,
        "camera-focus" => CenterMode::CameraFocus,
        "camera-mean" => CenterMode::CameraMean,
        "origin" => CenterMode::None,
        _ => {
            return Err(error(
                ErrorCode::InvalidArgument,
                "random_init_center",
                "unknown random seed center",
            ));
        }
    };
    let median = match config.random_init_spread.as_str() {
        "median" => true,
        "mean" => false,
        _ => {
            return Err(error(
                ErrorCode::InvalidArgument,
                "random_init_spread",
                "unknown random seed spread statistic",
            ));
        }
    };
    let scale = f64::from(config.random_init_std);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "random_init_std",
            "random seed standard-deviation scale must be finite and positive",
        ));
    }
    let count = point_count(config)?;
    let camera_count = dataset
        .split
        .train
        .len()
        .checked_add(dataset.split.validation.len())
        .ok_or_else(budget_error)?;
    if camera_count == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "train_split",
            "random seed cloud requires training cameras",
        ));
    }
    let center_scratch = match mode {
        CenterMode::CameraMedian => size_of::<[f64; 3]>() + 2 * size_of::<f64>(),
        CenterMode::CameraFocus => 3 * size_of::<[f64; 3]>() + size_of::<bool>(),
        CenterMode::CameraMean => size_of::<[f64; 3]>(),
        _ => 0,
    };
    let spread_scratch = if median { size_of::<f64>() } else { 0 };
    let camera_bytes = (camera_count as u64)
        .checked_mul((size_of::<[f64; 12]>() + center_scratch.max(spread_scratch)) as u64)
        .ok_or_else(budget_error)?;
    let point_bytes = (count as u64)
        .checked_mul(size_of::<ColmapPoint3D>() as u64)
        .ok_or_else(budget_error)?;
    if camera_bytes.max(point_bytes) > max_host_bytes
        || point_bytes > isize::MAX as u64
        || camera_bytes > isize::MAX as u64
    {
        return Err(budget_error());
    }
    let (center, axes, extent) = {
        let cameras = training_cameras(dataset, camera_count, cancel)?;
        fit(&cameras, mode, distribution, median, scale, cancel)?
    };

    let mut rng = Mt64::new(42);
    let mut spare = None;
    let mut points = reserve(count)?;
    for index in 0..count {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let mut sample = Vec3::zeros();
        for value in sample.iter_mut() {
            *value = if distribution == Distribution::Box {
                signed_uniform(&mut rng)?
            } else {
                normal(&mut rng, &mut spare, cancel)?
            };
        }
        if distribution == Distribution::Ellipsoid {
            let radius = uniform(&mut rng)?.cbrt();
            sample *= radius / squared_norm(sample).sqrt().max(1e-300);
        }
        let scaled = extent.component_mul(&sample);
        let mut xyz = spirula_core::vec3_array(&center);
        for (row, coord) in xyz.iter_mut().enumerate() {
            for (column, value) in scaled.iter().enumerate() {
                *coord = value.mul_add(axes[(row, column)], *coord);
            }
        }
        if xyz.iter().any(|coord| !coord.is_finite()) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "random_init_std",
                "random seed coordinate is nonfinite",
            ));
        }
        let mut rgb = [0; 3];
        for channel in &mut rgb {
            *channel = rng.next()? as u8;
        }
        points.push(ColmapPoint3D {
            point3d_id: index as u64 + 1,
            xyz,
            rgb,
            error: 0.0,
            track: Vec::new(),
        });
    }
    cancel.check()?;
    Ok(ColmapPoints3D { points })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colmap::{DatasetFormat, DatasetLoadSummary, LoadedFrame, SplitIndices};
    use spirula_core::{CameraModel, CancelReason, DistortionTier};

    fn dataset() -> ParsedDataset {
        let frames = (0..10)
            .map(|index| {
                let [x, y, z] = if index < 8 {
                    [
                        2.0 + if index & 1 != 0 { 1.0 } else { -1.0 },
                        -1.0 + if index & 2 != 0 { 3.0 } else { -3.0 },
                        3.0 + if index & 4 != 0 { 2.0 } else { -2.0 },
                    ]
                } else if index == 8 {
                    [2.0, -1.0, 3.0]
                } else {
                    [1000.0, -1000.0, 1000.0]
                };
                LoadedFrame {
                    image_id: index + 1,
                    camera_id: 1,
                    name: String::new(),
                    path: Default::default(),
                    c2w: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z],
                    width: 1,
                    height: 1,
                    intrins: [1.0, 1.0, 0.5, 0.5],
                    model: CameraModel::Pinhole,
                    distortion: DistortionTier::None,
                    dist_coeffs: Default::default(),
                    redistort: Default::default(),
                    observations: Vec::new(),
                }
            })
            .collect();
        ParsedDataset {
            dataset_dir: Default::default(),
            recon_dir: Default::default(),
            format: DatasetFormat::Colmap,
            cameras: Default::default(),
            frames,
            points: Default::default(),
            split: SplitIndices {
                train: vec![0, 1, 3, 4, 5, 7, 8],
                eval: vec![9],
                validation: vec![2, 6],
            },
            summary: DatasetLoadSummary {
                path: String::new(),
                format: "colmap".into(),
                recon_dir: String::new(),
                num_cameras: 1,
                num_images: 10,
                num_points: 0,
                num_train: 7,
                num_eval: 1,
                num_validation: 2,
            },
            center_mode: String::new(),
            center: [0.0; 3],
            center_json: [0.0; 3],
            raw_to_file: [0.0; 16],
            train_frame_scale: 1.0,
            train_to_normalized: [0.0; 16],
            normalized_rotation: [0.0; 9],
        }
        .with_identity_scene()
    }

    fn assert_xyz(point: &ColmapPoint3D, expect: [f64; 3]) {
        for (actual, expect) in point.xyz.into_iter().zip(expect) {
            assert!((actual - expect).abs() <= 4e-14, "{actual} != {expect}");
        }
    }

    /// Apple arm64 libc++, clang++ `-O3`, with one shared engine for both distributions.
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
    #[test]
    fn pinned_normal_draw_bits_with_rgb_interleaving() {
        let mut rng = Mt64::new(42);
        let mut spare = None;
        let cancel = CancelToken::new();
        let rows = [
            (
                [
                    0x3ff4_b37d_0b4d_aa8f,
                    0x3fe6_8f43_8d8a_ec29,
                    0x3fd9_7876_2f4a_05df,
                ],
                [85, 124, 32],
            ),
            (
                [
                    0xbfe2_5efc_1275_57c6,
                    0xbfe9_67a1_9c69_45a5,
                    0xbff6_98cd_cd7b_017f,
                ],
                [97, 75, 70],
            ),
            (
                [
                    0x3ff6_9d26_7030_b341,
                    0x3ff0_c363_8961_767e,
                    0x3ff9_7dce_06bd_6329,
                ],
                [33, 39, 75],
            ),
        ];
        for (normals, rgb) in rows {
            for bits in normals {
                assert_eq!(
                    normal(&mut rng, &mut spare, &cancel).unwrap().to_bits(),
                    bits
                );
            }
            assert_eq!(rgb.map(|_| rng.next().unwrap() as u8), rgb);
        }
    }

    /// Pinned `RandomPoints.cpp.o` CPU sample, Apple arm64 libc++, seed 42.
    #[test]
    fn pinned_shapes_and_interleaved_rgb_draws() {
        let mut data = dataset();
        let origins = [
            [-5.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.0, -3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, -2.0],
            [0.0, 0.0, 2.0],
        ];
        for (frame, [origin_x, origin_y, origin_z]) in data.frames.iter_mut().zip(origins) {
            frame.c2w[3] = origin_x;
            frame.c2w[7] = origin_y;
            frame.c2w[11] = origin_z;
        }
        data.split.train = vec![0, 2, 3, 5];
        data.split.validation = vec![1, 4];
        data.split.eval = vec![6, 7, 8, 9];
        let cancel = CancelToken::new();
        let gaussian_colors = [[85, 124, 32], [97, 75, 70], [33, 39, 75]];
        let cases = [
            (
                "isotropic-gaussian",
                [
                    [2.658548244850313, 1.4486131804845241, 0.8177658113001601],
                    [-1.1796526885260497, -1.6313100509470249, -2.902012228851334],
                    [2.9041925656064445, 2.152823673783584, 3.2737436873552004],
                ],
                gaussian_colors,
            ),
            (
                "anisotropic-gaussian",
                [
                    [3.734937848298328, 1.221075496180833, 0.45954471363619365],
                    [-1.6572689560015461, -1.3750756632068342, -1.630790087147236],
                    [4.080038326572051, 1.8146736969325936, 1.8396851329992105],
                ],
                gaussian_colors,
            ),
            (
                "ellipsoid",
                [
                    [5.2895886707873885, 1.7293425950091776, 0.6508281020198879],
                    [-0.4884533470364789, -0.761783282176815, -0.2464403200422176],
                    [4.585405101954321, -0.5550316675523397, 0.5185907093208072],
                ],
                [[124, 32, 0], [70, 216, 46], [201, 197, 148]],
            ),
            (
                "box",
                [
                    [2.5515553295453897, 0.8341883631281845, 1.0085808029921062],
                    [0.7457030410826404, -0.7626738032628909, -0.9045035930513167],
                    [1.852712867224986, 0.8240288543922772, 1.3061990232096623],
                ],
                [[78, 85, 124], [97, 75, 70], [40, 54, 114]],
            ),
        ];
        for (name, coordinates, colors) in cases {
            let config = TrainConfig {
                cap_max: 10,
                random_init_fraction: 0.25,
                random_init_distribution: name.into(),
                random_init_center: "origin".into(),
                random_init_spread: "mean".into(),
                ..TrainConfig::default()
            };
            let cloud = random_seed_cloud(&data, &config, 4096, &cancel).unwrap();
            assert_eq!(cloud.num(), 3, "{name}");
            for (index, ((point, rgb), xyz)) in
                cloud.points.iter().zip(colors).zip(coordinates).enumerate()
            {
                assert_xyz(point, xyz);
                assert_eq!(point.rgb, rgb, "{name}, point {index}");
                assert_eq!(point.point3d_id, index as u64 + 1);
                assert!(point.track.is_empty());
            }
        }
    }

    /// Pinned `RandomPoints.cpp.o` box sample where Jacobi stops before its first sweep.
    #[test]
    fn pinned_box_preserves_coordinate_axes_below_jacobi_cutoff() {
        let mut data = dataset();
        let tiny = 2.0_f64.powi(-25);
        let origins = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
            [tiny, tiny, 0.0],
            [-tiny, -tiny, 0.0],
        ];
        for (frame, [origin_x, origin_y, origin_z]) in data.frames.iter_mut().zip(origins) {
            frame.c2w[3] = origin_x;
            frame.c2w[7] = origin_y;
            frame.c2w[11] = origin_z;
        }
        data.split.train = (0..8).collect();
        data.split.validation.clear();
        data.split.eval = vec![8, 9];
        let config = TrainConfig {
            cap_max: 3,
            random_init_fraction: 1.0,
            random_init_distribution: "box".into(),
            random_init_center: "origin".into(),
            random_init_spread: "mean".into(),
            ..TrainConfig::default()
        };
        let cloud = random_seed_cloud(&data, &config, 4096, &CancelToken::new()).unwrap();
        let expected = [
            (
                [0.2408094380034554, 0.4367282985802363, 0.8838846938191529],
                [78, 85, 124],
            ),
            (
                [-0.220164962808853, -0.3916615446983712, 0.258319110902751],
                [97, 75, 70],
            ),
            (
                [0.2378766404517002, 0.5656007682489939, 0.6417985635740574],
                [40, 54, 114],
            ),
        ];
        assert_eq!(cloud.num(), expected.len());
        for (point, (xyz, rgb)) in cloud.points.iter().zip(expected) {
            assert_xyz(point, xyz);
            assert_eq!(point.rgb, rgb);
        }
    }

    /// Pinned `RandomPoints.cpp` and `DatasetCommon.cpp`, Apple arm64
    /// clang++ `-O3 -DNDEBUG -std=gnu++17`, seed 42 and nine input cameras.
    #[test]
    fn pinned_default_median_and_camera_scratch_budget() {
        let data = dataset();
        let config = TrainConfig {
            cap_max: 1,
            random_init_fraction: 0.0,
            ..TrainConfig::default()
        };
        let cancel = CancelToken::new();
        let budget = 9 * (96 + 24 + 8 + 8);
        let cloud = random_seed_cloud(&data, &config, budget, &cancel).unwrap();
        assert_eq!(cloud.num(), 1);
        assert_xyz(
            &cloud.points[0],
            [2.8597294361648897, 1.7949715578454017, 4.52294871669789],
        );
        assert_eq!(cloud.points[0].rgb, [85, 124, 32]);
        assert_eq!(
            random_seed_cloud(&data, &config, budget - 1, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed,
        );
    }

    #[test]
    fn output_budget_and_cancellation() {
        let data = dataset();
        let config = TrainConfig {
            cap_max: 32,
            random_init_fraction: 1.0,
            ..TrainConfig::default()
        };
        let cancel = CancelToken::new();
        let budget = 32 * size_of::<ColmapPoint3D>() as u64;
        assert_eq!(
            random_seed_cloud(&data, &config, budget, &cancel)
                .unwrap()
                .num(),
            32,
        );
        assert_eq!(
            random_seed_cloud(&data, &config, budget - 1, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed,
        );
        cancel.request(CancelReason::User);
        assert_eq!(
            random_seed_cloud(&data, &config, budget, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled,
        );
    }

    #[test]
    fn rejects_training_cameras_without_spread() {
        let mut data = dataset();
        data.split.train = vec![8];
        data.split.validation.clear();
        let config = TrainConfig {
            cap_max: 1,
            ..TrainConfig::default()
        };
        assert_eq!(
            random_seed_cloud(&data, &config, 4096, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange,
        );
    }

    #[test]
    fn dense_moments_keep_the_pinned_axis_direction_and_order() {
        let fixtures = [
            (
                Mat3::new(29.0, 15.0, 23.0, 15.0, 11.0, 14.0, 23.0, 14.0, 22.0),
                [
                    [
                        0.690_585_162_337_315_5,
                        0.401_645_663_171_685_3,
                        0.601_475_597_854_909_3,
                    ],
                    [
                        -0.695_290_662_366_900_2,
                        0.597_677_676_050_862_2,
                        0.399_189_541_916_917,
                    ],
                    [
                        0.199_155_789_232_803_9,
                        0.693_874_741_438_119_8,
                        -0.692_007_814_124_408_2,
                    ],
                ],
            ),
            (
                Mat3::from_element(1.0) + Mat3::identity(),
                [
                    [0.577_350_269_189_625_8; 3],
                    [
                        -0.408_248_290_463_863,
                        -0.408_248_290_463_863,
                        0.816_496_580_927_726_1,
                    ],
                    [
                        std::f64::consts::FRAC_1_SQRT_2,
                        -std::f64::consts::FRAC_1_SQRT_2,
                        0.0,
                    ],
                ],
            ),
        ];
        for (moment, expected_axes) in fixtures {
            let (values, axes) = principal_axes(moment);
            assert!(values[0] >= values[1] && values[1] >= values[2]);
            let reconstructed = axes * Mat3::from_diagonal(&values) * axes.transpose();
            assert!((reconstructed - moment).norm() < 1e-12);
            for (column, expected) in axes.column_iter().zip(expected_axes) {
                assert!(
                    (column - Vec3::from(expected)).norm() < 1e-12,
                    "{column:?} != {expected:?} (values {values:?})"
                );
            }
        }
    }

    #[test]
    fn pinned_dense_camera_box_matches_full_seed_coordinates_and_rgb() {
        let mut data = dataset();
        let origins = [
            [1.0, 3.0, -2.0],
            [4.0, -1.0, 2.0],
            [2.0, -2.0, 1.0],
            [-3.0, 5.0, -1.0],
        ];
        for (frame, [origin_x, origin_y, origin_z]) in data.frames.iter_mut().zip(origins) {
            frame.c2w[3] = origin_x;
            frame.c2w[7] = origin_y;
            frame.c2w[11] = origin_z;
        }
        data.split.train = vec![0, 1, 2, 3];
        data.split.validation.clear();
        data.split.eval = vec![4, 5, 6, 7, 8, 9];
        let cloud = random_seed_cloud(
            &data,
            &TrainConfig {
                cap_max: 3,
                random_init_fraction: 1.0,
                random_init_distribution: "box".into(),
                random_init_center: "origin".into(),
                random_init_spread: "mean".into(),
                random_init_std: 1.0,
                ..Default::default()
            },
            4096,
            &CancelToken::new(),
        )
        .unwrap();
        let expected = [
            (
                [
                    -1.430_393_915_716_541_5,
                    3.346_563_542_107_280_6,
                    -0.489_905_367_846_048_66,
                ],
                [78, 85, 124],
            ),
            (
                [
                    -1.137_972_684_777_852_6,
                    0.036_171_335_872_492_265,
                    -0.956_477_439_330_657_8,
                ],
                [97, 75, 70],
            ),
            (
                [
                    -0.921_101_384_315_964_4,
                    2.709_428_363_071_811,
                    0.051_222_823_877_400_216,
                ],
                [40, 54, 114],
            ),
        ];
        assert_eq!(cloud.points.len(), expected.len());
        for (point, (xyz, rgb)) in cloud.points.iter().zip(expected) {
            assert_xyz(point, xyz);
            assert_eq!(point.rgb, rgb);
        }
    }
}
