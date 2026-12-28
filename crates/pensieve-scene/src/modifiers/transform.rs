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
        let matrix = self.matrix().as_dmat4();
        let linear = DMat3::from_mat4(matrix);
        for row in preview.transforms_mut().as_chunks_mut::<10>().0 {
            let p = glam::Vec3::from_slice(row).as_dvec3();
            let rotation = DQuat::from_array([row[4], row[5], row[6], row[3]].map(f64::from));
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
        Ok(())
    }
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
fn principal_axes(f: DMat3) -> Result<(DMat3, DVec3), ModifierError> {
    let mut cols = [f.x_axis, f.y_axis, f.z_axis];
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
            let tangent = tau.signum() / (tau.abs() + tau.hypot(1.));
            let cosine = 1. / tangent.hypot(1.);
            cols[i] = (a - b * tangent) * cosine;
            cols[j] = (b + a * tangent) * cosine;
        }
        if converged {
            // Stable descending order, fixed sweep order for equal radii. Flip
            // the last axis after odd permutations to keep the frame proper.
            cols.sort_by(|a, b| b.length_squared().total_cmp(&a.length_squared()));
            let radii = DVec3::from_array(cols.map(DVec3::length));
            if radii.min_element() <= 0. || !radii.is_finite() {
                break;
            }
            let [x, y, z] = cols.map(DVec3::normalize);
            let mut axes = DMat3::from_cols(x, y, z);
            if axes.determinant() < 0. {
                axes.z_axis = -z;
            }
            return Ok((axes, radii));
        }
    }
    Err(ModifierError::DecompositionFailed)
}
