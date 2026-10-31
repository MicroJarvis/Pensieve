//! nalgebra aliases and domain validation helpers for CPU geometry.

use crate::{ContextKey, DomainError, ErrorCode};
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3};

const SINGULAR: f64 = 1e-12;
const ROTATION_TOL: f64 = 1e-9;

pub type Vec2 = Vector2<f64>;
pub type Vec3 = Vector3<f64>;
pub type Mat3 = Matrix3<f64>;
pub type Quat = UnitQuaternion<f64>;

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::InvalidArgument, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}
pub(crate) fn out_of_range(field: &str, expected: &str, actual: impl Into<String>) -> DomainError {
    DomainError::try_new(
        ErrorCode::ValueOutOfRange,
        format!("{field} is out of range"),
    )
    .expect("message")
    .with_context(ContextKey::Field, field)
    .expect("field")
    .with_context(ContextKey::Expected, expected)
    .expect("expected")
    .with_context(ContextKey::Actual, actual.into())
    .expect("actual")
}
pub(crate) fn unimplemented_opt(field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::UnimplementedOption, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

pub fn try_vec2(x: f64, y: f64) -> Result<Vec2, DomainError> {
    if x.is_finite() && y.is_finite() {
        Ok(Vector2::new(x, y))
    } else {
        Err(out_of_range("vector", "finite", "nonfinite"))
    }
}
pub fn try_vec3(x: f64, y: f64, z: f64) -> Result<Vec3, DomainError> {
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Ok(Vector3::new(x, y, z))
    } else {
        Err(out_of_range("vector", "finite", "nonfinite"))
    }
}
pub fn vec3_array(v: &Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

pub fn try_mat3_row_major(values: [f64; 9]) -> Result<Mat3, DomainError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(Matrix3::from_row_slice(&values))
    } else {
        Err(out_of_range("matrix", "finite", "nonfinite"))
    }
}
pub fn try_mat3_column_major(values: [f64; 9]) -> Result<Mat3, DomainError> {
    let mut row = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            row[r * 3 + c] = values[c * 3 + r];
        }
    }
    try_mat3_row_major(row)
}
pub fn mat3_row_major(m: &Mat3) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = m[(r, c)];
        }
    }
    out
}
pub fn mat3_column_major(m: &Mat3) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[c * 3 + r] = m[(r, c)];
        }
    }
    out
}

pub fn try_quat_wxyz(w: f64, x: f64, y: f64, z: f64) -> Result<Quat, DomainError> {
    if ![w, x, y, z].into_iter().all(|v| v.is_finite()) {
        return Err(out_of_range("quaternion", "finite", "nonfinite"));
    }
    let max = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
    if max == 0.0 {
        return Err(out_of_range("quaternion", "nonzero length", "0"));
    }
    let q = Quaternion::new(w / max, x / max, y / max, z / max);
    let norm = q.norm();
    if !norm.is_finite() || norm == 0.0 {
        return Err(out_of_range(
            "quaternion",
            "nonzero length",
            format!("{norm}"),
        ));
    }
    Ok(UnitQuaternion::new_normalize(q))
}
pub fn quat_wxyz(q: &Quat) -> [f64; 4] {
    let q = q.quaternion();
    [q.w, q.i, q.j, q.k]
}
pub fn quat_xyzw(q: &Quat) -> [f64; 4] {
    let q = q.quaternion();
    [q.i, q.j, q.k, q.w]
}
pub fn quat_to_rotation(q: &Quat) -> Mat3 {
    *q.to_rotation_matrix().matrix()
}
pub fn quat_rotate(q: &Quat, v: Vec3) -> Result<Vec3, DomainError> {
    let v = q.transform_vector(&v);
    try_vec3(v.x, v.y, v.z)
}

pub fn try_rotation(m: Mat3) -> Result<Mat3, DomainError> {
    let identity = Matrix3::identity();
    let near = |a: Mat3| {
        (0..3).all(|r| {
            (0..3).all(|c| {
                let actual: f64 = a[(r, c)];
                let expected: f64 = identity[(r, c)];
                actual.is_finite() && (actual - expected).abs() <= ROTATION_TOL
            })
        })
    };
    if !near(m.transpose() * m)
        || !near(m * m.transpose())
        || (m.determinant() - 1.0).abs() > ROTATION_TOL
    {
        return Err(invalid(
            "rotation",
            "matrix is not a proper rotation within 1e-9",
        ));
    }
    Ok(m)
}
pub fn try_inverse(m: Mat3) -> Result<Mat3, DomainError> {
    let d = m.determinant();
    if !d.is_finite() || d.abs() < SINGULAR {
        return Err(out_of_range("determinant", "nonzero", format!("{d}")));
    }
    m.try_inverse()
        .ok_or_else(|| out_of_range("determinant", "nonzero", format!("{d}")))
}
pub fn try_vec_scale(v: Vec3, s: f64) -> Result<Vec3, DomainError> {
    try_vec3(v.x * s, v.y * s, v.z * s)
}
pub fn try_vec_add(a: Vec3, b: Vec3) -> Result<Vec3, DomainError> {
    let v = a + b;
    try_vec3(v.x, v.y, v.z)
}
pub fn try_vec_sub(a: Vec3, b: Vec3) -> Result<Vec3, DomainError> {
    let v = a - b;
    try_vec3(v.x, v.y, v.z)
}
pub fn try_mat_vec(m: Mat3, v: Vec3) -> Result<Vec3, DomainError> {
    let v = m * v;
    try_vec3(v.x, v.y, v.z)
}
pub fn try_mat_mul(a: Mat3, b: Mat3) -> Result<Mat3, DomainError> {
    try_mat3_row_major(mat3_row_major(&(a * b)))
}
