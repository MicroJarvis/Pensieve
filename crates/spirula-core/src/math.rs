//! Finite `f64` vectors, row-major matrices, and `wxyz` quaternions.
//!
//! Numerical storage and operations are provided by `nalgebra`. This module
//! keeps the domain validation and row-major/`wxyz` interchange boundary used
//! by the rest of the workspace.

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3};

use crate::{ContextKey, DomainError, ErrorCode};

const SINGULAR: f64 = 1e-12;
const ROTATION_TOL: f64 = 1e-9;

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

fn finite(value: f64) -> bool {
    value.is_finite()
}

fn finite_slice(values: impl IntoIterator<Item = f64>) -> bool {
    values.into_iter().all(finite)
}

fn matrix_to_row_major(matrix: &Matrix3<f64>) -> [f64; 9] {
    let mut out = [0.0; 9];
    for row in 0..3 {
        for column in 0..3 {
            out[row * 3 + column] = matrix[(row, column)];
        }
    }
    out
}

/// Finite `nalgebra::Vector3` with the domain's checked construction boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3(Vector3<f64>);

impl Vec3 {
    pub fn try_new(x: f64, y: f64, z: f64) -> Result<Self, DomainError> {
        if finite_slice([x, y, z]) {
            Ok(Self(Vector3::new(x, y, z)))
        } else {
            Err(out_of_range("vector", "finite", "nonfinite"))
        }
    }

    pub fn x(self) -> f64 {
        self.0.x
    }
    pub fn y(self) -> f64 {
        self.0.y
    }
    pub fn z(self) -> f64 {
        self.0.z
    }
    pub fn to_array(self) -> [f64; 3] {
        [self.0.x, self.0.y, self.0.z]
    }

    pub fn dot(self, other: Self) -> f64 {
        self.0.dot(&other.0)
    }
    pub fn try_cross(self, other: Self) -> Result<Self, DomainError> {
        Self::try_from_vector(self.0.cross(&other.0))
    }
    pub fn length(self) -> f64 {
        self.0.norm()
    }
    pub fn try_scale(self, factor: f64) -> Result<Self, DomainError> {
        Self::try_from_vector(self.0 * factor)
    }
    pub fn try_add(self, other: Self) -> Result<Self, DomainError> {
        Self::try_from_vector(self.0 + other.0)
    }
    pub fn try_sub(self, other: Self) -> Result<Self, DomainError> {
        Self::try_from_vector(self.0 - other.0)
    }
    fn try_from_vector(value: Vector3<f64>) -> Result<Self, DomainError> {
        Self::try_new(value.x, value.y, value.z)
    }
}

impl std::ops::Add for Vec3 {
    type Output = Result<Self, DomainError>;
    fn add(self, other: Self) -> Self::Output {
        self.try_add(other)
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Result<Self, DomainError>;
    fn sub(self, other: Self) -> Self::Output {
        self.try_sub(other)
    }
}

/// Finite `nalgebra::Vector2`, used for pixels and normalized image coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec2(Vector2<f64>);

impl Vec2 {
    pub fn try_new(x: f64, y: f64) -> Result<Self, DomainError> {
        if finite_slice([x, y]) {
            Ok(Self(Vector2::new(x, y)))
        } else {
            Err(out_of_range("vector", "finite", "nonfinite"))
        }
    }
    pub(crate) fn new_finite(x: f64, y: f64) -> Result<Self, DomainError> {
        Self::try_new(x, y)
    }
    pub fn x(self) -> f64 {
        self.0.x
    }
    pub fn y(self) -> f64 {
        self.0.y
    }
}

/// Row-major 3×3 matrix backed by `nalgebra::Matrix3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3(Matrix3<f64>);

impl Mat3 {
    pub fn identity() -> Self {
        Self(Matrix3::identity())
    }

    pub fn try_from_row_major(m: [f64; 9]) -> Result<Self, DomainError> {
        if finite_slice(m) {
            Ok(Self(Matrix3::from_row_slice(&m)))
        } else {
            Err(out_of_range("matrix", "finite", "nonfinite"))
        }
    }

    pub fn try_from_column_major(column_major: [f64; 9]) -> Result<Self, DomainError> {
        let mut row_major = [0.0; 9];
        for row in 0..3 {
            for column in 0..3 {
                row_major[row * 3 + column] = column_major[column * 3 + row];
            }
        }
        Self::try_from_row_major(row_major)
    }

    pub fn row_major(self) -> [f64; 9] {
        let mut out = [0.0; 9];
        for row in 0..3 {
            for column in 0..3 {
                out[row * 3 + column] = self.0[(row, column)];
            }
        }
        out
    }

    pub fn column_major(self) -> [f64; 9] {
        let mut out = [0.0; 9];
        for row in 0..3 {
            for column in 0..3 {
                out[column * 3 + row] = self.0[(row, column)];
            }
        }
        out
    }

    pub fn try_mul_vec(self, vector: Vec3) -> Result<Vec3, DomainError> {
        Vec3::try_from_vector(self.0 * vector.0)
    }
    pub fn transpose(self) -> Self {
        Self(self.0.transpose())
    }
    pub fn determinant(self) -> f64 {
        self.0.determinant()
    }
    pub fn try_mul(self, other: Self) -> Result<Self, DomainError> {
        Self::try_from_row_major(matrix_to_row_major(&(self.0 * other.0)))
    }
    pub fn try_inverse(self) -> Result<Self, DomainError> {
        let det = self.determinant();
        if !finite(det) || det.abs() < SINGULAR {
            return Err(out_of_range("determinant", "nonzero", format!("{det}")));
        }
        let Some(inverse) = self.0.try_inverse() else {
            return Err(out_of_range("determinant", "nonzero", format!("{det}")));
        };
        Self::try_from_row_major(matrix_to_row_major(&inverse))
    }

    /// Proper rotation: both Gram matrices near `I`, determinant +1.
    pub fn try_rotation(self) -> Result<Self, DomainError> {
        let identity = Matrix3::identity();
        let gram_left = self.0.transpose() * self.0;
        let gram_right = self.0 * self.0.transpose();
        let near = |matrix: Matrix3<f64>| {
            (0..3).all(|row| {
                (0..3).all(|column| {
                    let actual: f64 = matrix[(row, column)];
                    let expected: f64 = identity[(row, column)];
                    finite(actual) && (actual - expected).abs() <= ROTATION_TOL
                })
            })
        };
        if !near(gram_left) || !near(gram_right) {
            return Err(invalid(
                "rotation",
                "matrix is not a proper rotation within 1e-9",
            ));
        }
        let det = self.determinant();
        if !finite(det) || (det - 1.0).abs() > ROTATION_TOL {
            return Err(invalid(
                "rotation",
                "matrix is not a proper rotation within 1e-9",
            ));
        }
        Ok(self)
    }
}

impl std::ops::Mul for Mat3 {
    type Output = Result<Self, DomainError>;
    fn mul(self, other: Self) -> Self::Output {
        self.try_mul(other)
    }
}

/// Unit quaternion backed by `nalgebra::UnitQuaternion` in `(w, x, y, z)` order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat(UnitQuaternion<f64>);

impl Quat {
    pub fn identity() -> Self {
        Self(UnitQuaternion::identity())
    }

    /// Normalize a finite nonzero quaternion with scale-safe input handling.
    pub fn try_from_wxyz(w: f64, x: f64, y: f64, z: f64) -> Result<Self, DomainError> {
        if !finite_slice([w, x, y, z]) {
            return Err(out_of_range("quaternion", "finite", "nonfinite"));
        }
        let max = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
        if max == 0.0 {
            return Err(out_of_range("quaternion", "nonzero length", "0"));
        }
        let q = Quaternion::new(w / max, x / max, y / max, z / max);
        let norm = q.norm();
        if !finite(norm) || norm == 0.0 {
            return Err(out_of_range(
                "quaternion",
                "nonzero length",
                format!("{norm}"),
            ));
        }
        Ok(Self(UnitQuaternion::new_normalize(q)))
    }

    pub fn wxyz(self) -> [f64; 4] {
        let q = self.0.quaternion();
        [q.w, q.i, q.j, q.k]
    }
    pub fn xyzw(self) -> [f64; 4] {
        let q = self.0.quaternion();
        [q.i, q.j, q.k, q.w]
    }
    pub fn conjugate(self) -> Self {
        Self(self.0.conjugate())
    }
    pub fn to_rotation(self) -> Mat3 {
        Mat3::try_from_row_major(matrix_to_row_major(self.0.to_rotation_matrix().matrix()))
            .expect("unit quaternion yields a finite rotation")
    }
    pub fn try_rotate(self, vector: Vec3) -> Result<Vec3, DomainError> {
        Vec3::try_from_vector(self.0.transform_vector(&vector.0))
    }
}

impl std::ops::Mul for Quat {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }
}
