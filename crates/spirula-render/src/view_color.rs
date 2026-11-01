//! Pinned fp32 SH0–4 plus spherical-beta colors and their parameter VJP.
//! SB follows the SH-only lower clamp, at the stored (not active) SH offset.
use nalgebra::Vector3;
use spirula_core::{ActiveColorBasis, ContextKey, DomainError, ErrorCode};
use std::ops::{Add, Mul, Sub};

pub const MAX_COLOR_ROW_FLOATS: usize = 120;
pub(crate) const COLOR_RESULT_FLOATS: usize = 129;

#[derive(Clone, Copy, Debug)]
pub struct ViewColorInput<'a> {
    pub basis: ActiveColorBasis,
    /// Unnormalized world direction from camera center to mean.
    pub direction: Vector3<f32>,
    pub dc: Vector3<f32>,
    pub row: &'a [f32],
    pub upstream: Vector3<f32>,
}

#[derive(Clone, Debug)]
pub struct ViewColorOutput {
    pub color: Vector3<f32>,
    pub dc_gradient: Vector3<f32>,
    pub direction_gradient: Vector3<f32>,
    /// Full stored row; inactive SH cells and unused tail are positive zero.
    pub row_gradient: [f32; MAX_COLOR_ROW_FLOATS],
}

pub(crate) fn color_error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("message")
        .with_context(ContextKey::Field, "view_color")
        .expect("field")
}

impl ViewColorInput<'_> {
    pub(crate) fn validate(self) -> Result<(), DomainError> {
        if self.row.len() != self.basis.stored().row_floats()
            || !self
                .direction
                .iter()
                .chain(self.dc.iter())
                .chain(self.upstream.iter())
                .chain(self.row)
                .all(|v| v.is_finite())
        {
            return Err(color_error("color row length or finite values invalid"));
        }
        if (self.basis.sh_degree() > 0 || self.basis.sb_lobes() > 0)
            && (!self.direction.norm_squared().is_finite() || self.direction.norm_squared() <= 0.0)
        {
            return Err(color_error(
                "view-dependent colors require a finite nonzero direction norm",
            ));
        }
        Ok(())
    }
}

impl ViewColorOutput {
    pub(crate) fn validate(&self) -> Result<(), DomainError> {
        if self
            .color
            .iter()
            .chain(self.dc_gradient.iter())
            .chain(self.direction_gradient.iter())
            .chain(&self.row_gradient)
            .all(|v| v.is_finite())
        {
            Ok(())
        } else {
            Err(color_error("nonfinite color forward or VJP"))
        }
    }
}

// First derivatives of SH's scalar polynomial basis. Domain-specific forward
// differentiation uses nalgebra vectors; the normalization VJP is explicit.
#[derive(Clone, Copy)]
struct Jet {
    value: f32,
    derivative: Vector3<f32>,
}
impl Jet {
    fn constant(value: f32) -> Self {
        Self {
            value,
            derivative: Vector3::zeros(),
        }
    }
    fn axis(value: f32, axis: usize) -> Self {
        let mut derivative = Vector3::zeros();
        derivative[axis] = 1.0;
        Self { value, derivative }
    }
}
impl Add for Jet {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            derivative: self.derivative + rhs.derivative,
        }
    }
}
impl Sub for Jet {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            derivative: self.derivative - rhs.derivative,
        }
    }
}
impl Mul for Jet {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            derivative: self.derivative * rhs.value + rhs.derivative * self.value,
        }
    }
}
impl Mul<f32> for Jet {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self {
            value: self.value * rhs,
            derivative: self.derivative * rhs,
        }
    }
}

#[allow(clippy::excessive_precision)]
fn sh_basis(dir: Vector3<f32>) -> [Jet; 24] {
    let x = Jet::axis(dir.x, 0);
    let y = Jet::axis(dir.y, 1);
    let z = Jet::axis(dir.z, 2);
    let z2 = z * z;
    let c1 = x * x - y * y;
    let s1 = x * y * 2.0;
    let c2 = x * c1 - y * s1;
    let s2 = x * s1 + y * c1;
    let c3 = x * c2 - y * s2;
    let s3 = x * s2 + y * c2;
    let b6 = z2 * 0.9461746957575601 - Jet::constant(0.3153915652525201);
    let b12 = z * (z2 * 1.865881662950577 - Jet::constant(1.119528997770346));
    let t0c = z2 * (-2.285228997322329) + Jet::constant(0.4570457994644658);
    let t0d = z * (z2 * (-4.683325804901025) + Jet::constant(2.007139630671868));
    let t1c = z2 * 3.31161143515146 - Jet::constant(0.47308734787878);
    [
        y * (-0.48860251190292),
        z * 0.48860251190292,
        x * (-0.48860251190292),
        s1 * 0.5462742152960395,
        y * z * (-1.092548430592079),
        b6,
        x * z * (-1.092548430592079),
        c1 * 0.5462742152960395,
        s2 * (-0.5900435899266435),
        s1 * z * 1.445305721320277,
        y * t0c,
        b12,
        x * t0c,
        c1 * z * 1.445305721320277,
        c2 * (-0.5900435899266435),
        s3 * 0.6258357354491763,
        s2 * z * (-1.770130769779931),
        s1 * t1c,
        y * t0d,
        z * b12 * 1.984313483298443 - b6 * 1.006230589874905,
        x * t0d,
        c1 * t1c,
        c2 * z * (-1.770130769779931),
        c3 * 0.6258357354491763,
    ]
}

const SOFTPLUS_BETA: f32 = 6.931_472;
fn softplus(x: f32) -> f32 {
    let bx = SOFTPLUS_BETA * x;
    (bx.max(0.0) + (1.0 + (-bx.abs()).exp()).ln()) / SOFTPLUS_BETA
}

/// Exact branch conventions: SH derivative survives raw SH == -0.5; SB's
/// hemisphere is strictly positive, and its n<1 direction slope uses the
/// reference log(d)>=log(1e-3) guard (not the forward weight).
pub fn evaluate_view_color(input: ViewColorInput<'_>) -> Result<ViewColorOutput, DomainError> {
    input.validate()?;
    let degree = input.basis.sh_degree();
    let k = (degree * (degree + 2)) as usize;
    let dependent = degree > 0 || input.basis.sb_lobes() > 0;
    let inverse_norm = if dependent {
        1.0 / input.direction.norm()
    } else {
        0.0
    };
    let dir = input.direction * inverse_norm;
    let basis = sh_basis(dir);
    let mut raw = input.dc * 0.282_094_8;
    for (cell, b) in basis.iter().enumerate().take(k) {
        raw += Vector3::from_row_slice(&input.row[3 * cell..3 * cell + 3]) * b.value;
    }
    let mut output = ViewColorOutput {
        color: raw.map(|v| (v + 0.5).max(0.0)),
        dc_gradient: Vector3::zeros(),
        direction_gradient: Vector3::zeros(),
        row_gradient: [0.0; 120],
    };
    let g = Vector3::new(
        if raw.x >= -0.5 { input.upstream.x } else { 0.0 },
        if raw.y >= -0.5 { input.upstream.y } else { 0.0 },
        if raw.z >= -0.5 { input.upstream.z } else { 0.0 },
    );
    output.dc_gradient = g * 0.282_094_8;
    let mut unit_gradient = Vector3::zeros();
    for (cell, b) in basis.iter().enumerate().take(k) {
        let coeff = Vector3::from_row_slice(&input.row[3 * cell..3 * cell + 3]);
        output.row_gradient[3 * cell..3 * cell + 3].copy_from_slice((g * b.value).as_slice());
        unit_gradient += b.derivative * coeff.dot(&g);
    }
    for lobe in 0..input.basis.sb_lobes() as usize {
        let at = 3 * (input.basis.sb_first_cell() + 2 * lobe);
        let rgb = Vector3::from_row_slice(&input.row[at..at + 3]);
        let theta = input.row[at + 3];
        let phi = input.row[at + 4];
        let beta = input.row[at + 5];
        let st = theta.sin();
        let ct = theta.cos();
        let sp = phi.sin();
        let cp = phi.cos();
        let axis = Vector3::new(st * cp, st * sp, ct);
        let d = dir.dot(&axis);
        if d <= 0.0 {
            continue;
        }
        let n = 4.0 * beta.exp();
        let log_d = d.ln();
        let weight = (n * log_d).exp();
        let amplitude = rgb.map(softplus);
        // Forward uses pow, as in the reference; VJP uses exp(n*log(d)).
        output.color += amplitude * d.powf(n);
        let grgb = (input.upstream * weight)
            .component_mul(&rgb.map(|v| 1.0 / (1.0 + (-SOFTPLUS_BETA * v).exp())));
        output.row_gradient[at..at + 3].copy_from_slice(grgb.as_slice());
        let s = input.upstream.dot(&amplitude);
        let slope_log = if n < 1.0 {
            log_d.max(-6.907_755_4)
        } else {
            log_d
        };
        let slope = s * n * ((n - 1.0) * slope_log).exp();
        unit_gradient += axis * slope;
        output.row_gradient[at + 3] = slope * dir.dot(&Vector3::new(ct * cp, ct * sp, -st));
        output.row_gradient[at + 4] = slope * (dir.y * st * cp - dir.x * st * sp);
        output.row_gradient[at + 5] = s * weight * n * log_d;
    }
    if dependent {
        output.direction_gradient = (unit_gradient - dir * unit_gradient.dot(&dir)) * inverse_norm;
    }
    output.validate()?;
    Ok(output)
}

pub(crate) fn decode_color_result(values: &[f32]) -> Result<ViewColorOutput, DomainError> {
    if values.len() != COLOR_RESULT_FLOATS {
        return Err(color_error("color result length"));
    }
    let mut row_gradient = [0.0; 120];
    row_gradient.copy_from_slice(&values[9..]);
    let output = ViewColorOutput {
        color: Vector3::from_row_slice(&values[..3]),
        dc_gradient: Vector3::from_row_slice(&values[3..6]),
        direction_gradient: Vector3::from_row_slice(&values[6..9]),
        row_gradient,
    };
    output.validate()?;
    Ok(output)
}
