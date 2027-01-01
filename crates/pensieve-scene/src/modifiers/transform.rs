//! Asset-space column vectors, T * R * S around the asset origin.
use super::ModifierError;
use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Deserializer, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Transform {
    pub translation: [f32; 3],
    /// Hamilton XYZW, as in LocalTransform. Packed Gaussian rows use WXYZ.
    pub rotation_xyzw: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: [0.; 3],
            rotation_xyzw: [0., 0., 0., 1.],
            scale: [1.; 3],
        }
    }
}

impl<'de> Deserialize<'de> for Transform {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            translation: [f32; 3],
            rotation_xyzw: [f32; 4],
            scale: [f32; 3],
        }
        let Fields {
            translation,
            rotation_xyzw,
            scale,
        } = Fields::deserialize(deserializer)?;
        let value = Self {
            translation,
            rotation_xyzw,
            scale,
        };
        value.validate().map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}

impl Transform {
    /// Accept only proper rotations. Scale has its own explicit, positive channels.
    pub fn from_rotation_matrix(rotation: DMat3) -> Result<Self, ModifierError> {
        if !rotation.is_finite()
            || (rotation.determinant() - 1.).abs() > 1e-6
            || !(rotation.transpose() * rotation).abs_diff_eq(DMat3::IDENTITY, 1e-6)
        {
            return Err(ModifierError::InvalidRotationMatrix);
        }
        Ok(Self {
            rotation_xyzw: DQuat::from_mat3(&rotation).normalize().as_quat().to_array(),
            ..Self::default()
        })
    }

    pub fn validate(&self) -> Result<(), ModifierError> {
        if !self.translation.iter().all(|v| v.abs() <= 1e6) {
            return Err(ModifierError::InvalidTranslation);
        }
        if !self.scale.iter().all(|v| (1e-6..=1e6).contains(v)) {
            return Err(ModifierError::InvalidScale);
        }
        let q = DQuat::from_array(self.rotation_xyzw.map(f64::from));
        if !q.is_finite() || (q.length_squared() - 1.).abs() > 1e-6 {
            return Err(ModifierError::InvalidRotation);
        }
        Ok(())
    }

    pub(super) fn apply(&self, row: &mut [f32]) -> Result<(), ModifierError> {
        let center = glam::Vec3::from_slice(&row[..3]).as_dvec3();
        let raw = DQuat::from_array([row[4], row[5], row[6], row[3]].map(f64::from));
        let logs = glam::Vec3::from_slice(&row[7..]).as_dvec3();
        if !center.is_finite()
            || !raw.is_finite()
            || raw.length_squared() == 0.
            || !valid_logs(logs)
        {
            return Err(ModifierError::InvalidGaussian);
        }
        let rotation = DQuat::from_array(self.rotation_xyzw.map(f64::from)).normalize();
        let scale = DVec3::from_array(self.scale.map(f64::from));
        let translation = DVec3::from_array(self.translation.map(f64::from));
        let position = rotation * (scale * center) + translation;
        let source = raw.normalize();
        let (orientation, log_radii) = if scale.min_element() == scale.max_element() {
            // Preserve the input axis order, including arbitrary spherical frames.
            (
                (rotation * source).normalize(),
                logs + DVec3::splat(scale.x.ln()),
            )
        } else {
            // Sigma' = F F^T. The right Jacobi rotations preserve this product.
            let f = DMat3::from_diagonal(scale)
                * DMat3::from_quat(source)
                * DMat3::from_diagonal(logs.exp());
            let (axes, radii) = principal_axes(f)?;
            (
                (rotation * DQuat::from_mat3(&axes)).normalize(),
                radii.map(f64::ln),
            )
        };
        store(row, position, orientation, log_radii)
    }
}

impl crate::LocalTransform {
    /// Apply the instance affine to a disposable preview. Decompose its
    /// covariance factor even for reflections, keeping a proper quaternion.
    pub fn transform_preview(
        self,
        preview: &mut pensieve_engine::PackedGaussians,
    ) -> Result<(), ModifierError> {
        transform_matrix_preview(self.matrix(), preview)
    }
}

/// Apply an arbitrary finite scene affine to a disposable Gaussian model.
/// The matrix is kept intact for centres and covariance, so a parent chain
/// with non-uniform scale is not reduced to a local approximation.
pub fn transform_matrix_preview(
    matrix: glam::Mat4,
    preview: &mut pensieve_engine::PackedGaussians,
) -> Result<(), ModifierError> {
    let matrix = matrix.as_dmat4();
    let linear = DMat3::from_mat4(matrix);
    if !linear.is_finite() {
        return Err(ModifierError::DecompositionFailed);
    }
    if !matrix.is_finite() {
        return Err(ModifierError::EvaluationFailed);
    }
    let sh_rotation = nearest_orthogonal(linear)?;
    for row in preview.transforms_mut().as_chunks_mut::<10>().0 {
        let p = glam::Vec3::from_slice(row).as_dvec3();
        let rotation = DQuat::from_array([row[4], row[5], row[6], row[3]].map(f64::from));
        if !rotation.is_finite() || rotation.length_squared() == 0. {
            return Err(ModifierError::InvalidRotation);
        }
        let logs = glam::Vec3::from_slice(&row[7..]).as_dvec3();
        let factor =
            linear * DMat3::from_quat(rotation.normalize()) * DMat3::from_diagonal(logs.exp());
        let (axes, radii) = principal_axes(factor)?;
        store(
            row,
            matrix.transform_point3(p),
            DQuat::from_mat3(&axes).normalize(),
            radii.map(f64::ln),
        )?;
    }
    rotate_sh_coefficients_matrix(preview, sh_rotation)?;
    Ok(())
}

/// Rotate the real Brush SH basis through a proper world-space quaternion.
/// The quadrature is exact for the degree-four basis products and is shared
/// by every row in the model, so source assets remain immutable and one
/// coefficient matrix is built per degree per instance.
pub fn rotate_sh_coefficients(
    model: &mut pensieve_engine::PackedGaussians,
    rotation: DQuat,
) -> Result<(), ModifierError> {
    if !rotation.is_finite() || rotation.length_squared() == 0. {
        return Err(ModifierError::InvalidRotation);
    }
    if model.sh_count() == 1 {
        return Ok(());
    }
    let rotation = rotation.normalize();
    if rotation.abs_diff_eq(DQuat::IDENTITY, 1e-12) {
        return Ok(());
    }
    let mut bands = Vec::new();
    for degree in 1..=4 {
        let start = degree * degree;
        if start >= model.sh_count() {
            break;
        }
        bands.push((start, (2 * degree + 1).min(model.sh_count() - start)));
    }
    let matrices = bands
        .iter()
        .map(|&(start, width)| rotation_matrix(rotation, start, width))
        .collect::<Result<Vec<_>, _>>()?;
    let k = model.sh_count();
    let len = model.len();
    let sh = model.sh_mut();
    for row in 0..len {
        let coefficients = &mut sh[row * k * 3..(row + 1) * k * 3];
        for ((start, width), matrix) in bands.iter().zip(&matrices) {
            let mut source = vec![[0.0f32; 3]; *width];
            for column in 0..*width {
                source[column].copy_from_slice(
                    &coefficients[(*start + column) * 3..(*start + column + 1) * 3],
                );
            }
            for target in 0..*width {
                for channel in 0..3 {
                    coefficients[(*start + target) * 3 + channel] = (0..*width)
                        .map(|column| source[column][channel] * matrix[target][column] as f32)
                        .sum();
                }
            }
        }
    }
    Ok(())
}

/// Apply an orthogonal world transform to SH coefficients. Reflections are
/// represented as inversion followed by a proper rotation. Inversion changes
/// the sign of the odd spherical-harmonic bands, which preserves the handedness
/// of the nearest orthogonal factor without introducing an arbitrary half-turn.
fn rotate_sh_coefficients_matrix(
    model: &mut pensieve_engine::PackedGaussians,
    matrix: DMat3,
) -> Result<(), ModifierError> {
    if !matrix.is_finite() || matrix.determinant().abs() <= f64::EPSILON {
        return Err(ModifierError::InvalidRotationMatrix);
    }
    let reflected = matrix.determinant() < 0.;
    let proper = if reflected { -matrix } else { matrix };
    let rotation = DQuat::from_mat3(&proper);
    if !rotation.is_finite() || rotation.length_squared() == 0. {
        return Err(ModifierError::InvalidRotation);
    }
    rotate_sh_coefficients(model, rotation.normalize())?;
    if reflected {
        let k = model.sh_count();
        let len = model.len();
        let sh = model.sh_mut();
        for degree in [1, 3] {
            let start = degree * degree;
            if start >= k {
                continue;
            }
            let width = (2 * degree + 1).min(k - start);
            for row in 0..len {
                let coefficients = &mut sh[row * k * 3..(row + 1) * k * 3];
                for coefficient in start..start + width {
                    for channel in 0..3 {
                        coefficients[coefficient * 3 + channel] =
                            -coefficients[coefficient * 3 + channel];
                    }
                }
            }
        }
    }
    Ok(())
}

fn sh_basis(direction: DVec3) -> [f64; 25] {
    let [x, y, z] = direction.to_array();
    let z2 = z * z;
    let fc1 = x * x - y * y;
    let fs1 = 2. * x * y;
    let fc2 = x * fc1 - y * fs1;
    let fs2 = x * fs1 + y * fc1;
    let fc3 = x * fc2 - y * fs2;
    let fs3 = x * fs2 + y * fc2;
    let p6 = 0.946_174_695_757_560_1 * z2 - 0.315_391_565_252_520_05;
    let p12 = z * (1.865_881_662_950_577 * z2 - 1.119_528_997_770_346);
    [
        0.282_094_791_773_878_14,
        -0.488_602_511_902_919_9 * y,
        0.488_602_511_902_919_9 * z,
        -0.488_602_511_902_919_9 * x,
        0.546_274_215_296_039_6 * fs1,
        -1.092_548_430_592_079_2 * z * y,
        p6,
        -1.092_548_430_592_079_2 * z * x,
        0.546_274_215_296_039_6 * fc1,
        -0.590_043_589_926_643_5 * fs2,
        1.445_305_721_320_277 * z * fs1,
        (-2.285_228_997_322_182 * z2 + 0.457_045_799_464_436) * y,
        p12,
        (-2.285_228_997_322_182 * z2 + 0.457_045_799_464_436) * x,
        1.445_305_721_320_277 * z * fc1,
        -0.590_043_589_926_643_5 * fc2,
        0.625_835_735_449_176_1 * fs3,
        -1.770_130_769_779_930_4 * z * fs2,
        (3.311_611_435_151_46 * z2 - 0.473_087_347_878_78) * fs1,
        z * (-4.683_325_804_901_025 * z2 + 2.007_139_630_671_867) * y,
        1.984_313_483_298_443 * z * p12 - 1.006_230_589_668_795 * p6,
        z * (-4.683_325_804_901_025 * z2 + 2.007_139_630_671_867) * x,
        (3.311_611_435_151_46 * z2 - 0.473_087_347_878_78) * fc1,
        -1.770_130_769_779_930_4 * z * fc2,
        0.625_835_735_449_176_1 * fc3,
    ]
}

fn rotation_matrix(
    rotation: DQuat,
    start: usize,
    width: usize,
) -> Result<Vec<Vec<f64>>, ModifierError> {
    const Z: [f64; 12] = [
        -0.981_560_634_246_719_2,
        -0.904_117_256_370_474_9,
        -0.769_902_674_194_304_6,
        -0.587_317_954_286_617_5,
        -0.367_831_498_998_180_2,
        -0.125_233_408_511_468_9,
        0.125_233_408_511_468_9,
        0.367_831_498_998_180_2,
        0.587_317_954_286_617_5,
        0.769_902_674_194_304_9,
        0.904_117_256_370_474_9,
        0.981_560_634_246_719_2,
    ];
    const W: [f64; 12] = [
        0.047_175_336_386_511_83,
        0.106_939_325_995_318_43,
        0.160_078_328_543_346_22,
        0.203_167_426_723_065_92,
        0.233_492_536_538_354_8,
        0.249_147_045_813_402_77,
        0.249_147_045_813_402_77,
        0.233_492_536_538_354_8,
        0.203_167_426_723_065_92,
        0.160_078_328_543_346_22,
        0.106_939_325_995_318_43,
        0.047_175_336_386_511_83,
    ];
    let inverse = rotation.inverse();
    let mut gram = vec![vec![0.0; width]; width];
    let mut right = vec![vec![0.0; width]; width];
    for (z, weight) in Z.into_iter().zip(W) {
        let radius = (1. - z * z).sqrt();
        for index in 0..32 {
            let angle = std::f64::consts::TAU * index as f64 / 32.;
            let direction = DVec3::new(radius * angle.cos(), radius * angle.sin(), z);
            let source = sh_basis(inverse * direction);
            let target = sh_basis(direction);
            let target_band = &target[start..start + width];
            let source_band = &source[start..start + width];
            for row in 0..width {
                for column in 0..width {
                    gram[row][column] += weight * target_band[row] * target_band[column];
                    right[row][column] += weight * target_band[row] * source_band[column];
                }
            }
        }
    }
    solve(gram, right)
}

fn solve(
    mut left: Vec<Vec<f64>>,
    mut right: Vec<Vec<f64>>,
) -> Result<Vec<Vec<f64>>, ModifierError> {
    let n = left.len();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| left[a][column].abs().total_cmp(&left[b][column].abs()))
            .unwrap();
        if left[pivot][column].abs() <= f64::EPSILON {
            return Err(ModifierError::DecompositionFailed);
        }
        left.swap(column, pivot);
        right.swap(column, pivot);
        let scale = left[column][column];
        for item in &mut left[column][column..] {
            *item /= scale;
        }
        for item in &mut right[column] {
            *item /= scale;
        }
        for row in 0..n {
            if row == column {
                continue;
            }
            let factor = left[row][column];
            for index in column..n {
                left[row][index] -= factor * left[column][index];
            }
            for index in 0..n {
                right[row][index] -= factor * right[column][index];
            }
        }
    }
    Ok(right)
}

fn store(
    row: &mut [f32],
    position: DVec3,
    orientation: DQuat,
    log_radii: DVec3,
) -> Result<(), ModifierError> {
    let stored = log_radii.as_vec3();
    if !valid_logs(stored.as_dvec3()) || !position.as_vec3().is_finite() || !orientation.is_finite()
    {
        return Err(ModifierError::EvaluationFailed);
    }
    let [x, y, z, w] = (if orientation.w < 0. {
        -orientation
    } else {
        orientation
    })
    .as_quat()
    .to_array();
    row[..3].copy_from_slice(&position.as_vec3().to_array());
    row[3..7].copy_from_slice(&[w, x, y, z]);
    row[7..].copy_from_slice(&stored.to_array());
    Ok(())
}

fn valid_logs(logs: DVec3) -> bool {
    logs.is_finite()
        && logs.min_element() >= f64::from(f32::MIN_POSITIVE).ln()
        && logs.max_element() <= f64::from(f32::MAX).ln()
}

/// One-sided Jacobi SVD. Work on the factor to avoid squaring its condition
/// number. Use relative column correlation even for very small singular values.
fn svd(f: DMat3) -> Result<(DMat3, DVec3, DMat3), ModifierError> {
    if !f.is_finite() {
        return Err(ModifierError::DecompositionFailed);
    }
    let mut cols = [f.x_axis, f.y_axis, f.z_axis];
    let mut right = [DVec3::X, DVec3::Y, DVec3::Z];
    for _ in 0..24 {
        let mut converged = true;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let (a, b) = (cols[i], cols[j]);
            let (aa, bb, ab) = (a.length_squared(), b.length_squared(), a.dot(b));
            if ab.abs() <= 16. * f64::EPSILON * aa.sqrt() * bb.sqrt() {
                continue;
            }
            converged = false;
            let tau = (bb - aa) / (2. * ab);
            let tangent = if tau >= 0. {
                1. / (tau + tau.hypot(1.))
            } else {
                -1. / (-tau + tau.hypot(1.))
            };
            let cosine = 1. / tangent.hypot(1.);
            cols[i] = (a - b * tangent) * cosine;
            cols[j] = (b + a * tangent) * cosine;
            let (a, b) = (right[i], right[j]);
            right[i] = (a - b * tangent) * cosine;
            right[j] = (b + a * tangent) * cosine;
        }
        if converged {
            // Stable descending order, fixed sweep order for equal radii.
            let mut columns = (0..3)
                .map(|index| (cols[index], right[index]))
                .collect::<Vec<_>>();
            columns.sort_by(|(a, _), (b, _)| b.length_squared().total_cmp(&a.length_squared()));
            let radii = DVec3::new(
                columns[0].0.length(),
                columns[1].0.length(),
                columns[2].0.length(),
            );
            if radii.min_element() <= 0. || !radii.is_finite() {
                break;
            }
            let axes = DMat3::from_cols(
                columns[0].0.normalize(),
                columns[1].0.normalize(),
                columns[2].0.normalize(),
            );
            let right = DMat3::from_cols(columns[0].1, columns[1].1, columns[2].1);
            return Ok((axes, radii, right));
        }
    }
    Err(ModifierError::DecompositionFailed)
}

fn principal_axes(f: DMat3) -> Result<(DMat3, DVec3), ModifierError> {
    let (mut axes, radii, _) = svd(f)?;
    // The covariance frame is sign-ambiguous. Keep a proper quaternion in the
    // packed row while preserving the same covariance and ordered radii.
    if axes.determinant() < 0. {
        axes.z_axis = -axes.z_axis;
    }
    Ok((axes, radii))
}

fn nearest_orthogonal(f: DMat3) -> Result<DMat3, ModifierError> {
    let (left, _, right) = svd(f)?;
    let matrix = left * right.transpose();
    if !matrix.is_finite() {
        return Err(ModifierError::DecompositionFailed);
    }
    Ok(matrix)
}
