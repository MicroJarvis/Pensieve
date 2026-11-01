//! P4-F09: analytic parameter VJP for the admitted pinhole / SH0 path.
use crate::{RasterVjpOutput, RenderRequest, SourceGradient};
use nalgebra::{Matrix2, SMatrix, Vector4};
use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, GaussianSplat, Mat3, SH_C0, Vec3,
};
use std::mem::size_of;

pub const PARAMETER_VJP_CONTRACT_VERSION: u32 = 1;

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("parameter VJP error")
        .with_context(ContextKey::Field, field)
        .expect("parameter VJP field")
}

/// Gradients in the stored splat parameterization, in full-scene order.
/// Rotation is wxyz at the current unit quaternion, including the derivative
/// of normalization. An optimizer must normalize the updated quaternion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterGradient {
    pub source_index: u32,
    pub mean: [f64; 3],
    pub rotation_wxyz: [f64; 4],
    pub scale_log: [f64; 3],
    pub opacity_logit: f64,
    pub dc: [f64; 3],
}

impl ParameterGradient {
    fn zero(source_index: u32) -> Self {
        Self {
            source_index,
            mean: [0.0; 3],
            rotation_wxyz: [0.0; 4],
            scale_log: [0.0; 3],
            opacity_logit: 0.0,
            dc: [0.0; 3],
        }
    }

    pub fn validate(&self) -> Result<(), DomainError> {
        if self
            .mean
            .iter()
            .chain(&self.rotation_wxyz)
            .chain(&self.scale_log)
            .chain(&self.dc)
            .copied()
            .chain([self.opacity_logit])
            .any(|v| !v.is_finite())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "parameter_gradient",
                "non-finite parameter gradient",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionVjpOptions {
    pub max_host_bytes: u64,
}

impl Default for ProjectionVjpOptions {
    fn default() -> Self {
        Self {
            max_host_bytes: 256 << 20,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParameterVjpOutput {
    pub contract_version: u32,
    pub gradients: Vec<ParameterGradient>,
    pub retained_host_bytes: u64,
    /// Dense output plus fixed-size stack math; excludes caller-owned inputs.
    pub host_peak_bound_bytes: u64,
}

impl ParameterVjpOutput {
    pub fn validate(&self, full_splat_count: usize) -> Result<(), DomainError> {
        if self.contract_version != PARAMETER_VJP_CONTRACT_VERSION {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "contract_version",
                "unsupported parameter VJP version",
            ));
        }
        if self.gradients.len() != full_splat_count
            || self
                .gradients
                .iter()
                .enumerate()
                .any(|(i, g)| g.source_index as usize != i)
            || self.retained_host_bytes
                != (self.gradients.capacity() * size_of::<ParameterGradient>()) as u64 + 256
            || self.host_peak_bound_bytes < self.retained_host_bytes
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "parameter_gradient",
                "invalid parameter VJP structure",
            ));
        }
        for gradient in &self.gradients {
            gradient.validate()?;
        }
        Ok(())
    }
}

pub struct CpuProjectionVjp;

impl CpuProjectionVjp {
    /// Apply the projection Jacobian at `request` to arbitrary projected
    /// adjoints. The training caller chains this with its matching raster VJP.
    pub fn run(
        request: &RenderRequest,
        raster: &RasterVjpOutput,
        options: ProjectionVjpOptions,
    ) -> Result<ParameterVjpOutput, DomainError> {
        Self::run_cancellable(request, raster, options, &CancelToken::new())
    }

    pub fn run_cancellable(
        request: &RenderRequest,
        raster: &RasterVjpOutput,
        options: ProjectionVjpOptions,
        cancel: &CancelToken,
    ) -> Result<ParameterVjpOutput, DomainError> {
        let (retained, peak) = preflight(request, raster, options, cancel)?;
        let mut gradients = Vec::with_capacity(request.scene.len());
        for (splat, adjoint) in request.scene.splats().iter().zip(&raster.gradients) {
            cancel.check()?;
            gradients.push(parameter_vjp(request, splat, adjoint)?);
        }
        let output = ParameterVjpOutput {
            contract_version: PARAMETER_VJP_CONTRACT_VERSION,
            gradients,
            retained_host_bytes: retained,
            host_peak_bound_bytes: peak,
        };
        output.validate(request.scene.len())?;
        Ok(output)
    }
}

pub(crate) fn preflight(
    request: &RenderRequest,
    raster: &RasterVjpOutput,
    options: ProjectionVjpOptions,
    cancel: &CancelToken,
) -> Result<(u64, u64), DomainError> {
    cancel.check()?;
    crate::tiles::validate_request(request)?;
    raster.validate(request.scene.len())?;
    if (raster.width, raster.height) != (request.camera.width(), request.camera.height()) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "image_size",
            "projection VJP request/raster dimensions differ",
        ));
    }
    let retained = (request.scene.len() as u64)
        .checked_mul(size_of::<ParameterGradient>() as u64)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "parameter output byte overflow",
            )
        })?;
    let peak = retained.checked_add(4096).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "host_bytes",
            "parameter peak byte overflow",
        )
    })?;
    if peak > options.max_host_bytes {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "host_bytes",
            format!(
                "projection VJP needs {peak} bytes, budget is {}",
                options.max_host_bytes
            ),
        ));
    }
    Ok((retained, peak))
}

fn parameter_vjp(
    request: &RenderRequest,
    splat: &GaussianSplat,
    g: &SourceGradient,
) -> Result<ParameterGradient, DomainError> {
    let mut out = ParameterGradient::zero(g.source_index);
    if g.color
        .iter()
        .chain(&g.pixel)
        .chain(&g.covariance)
        .copied()
        .chain([g.opacity, g.ray_depth])
        .all(|v| v == 0.0)
    {
        return Ok(out);
    }
    let pose = request.camera.pose();
    let view = pose.rotation().transpose();
    let c = view * (splat.mean() - pose.translation());
    let d = -c.z;
    if !d.is_finite() || d <= 0.0 || !c.iter().all(|v| v.is_finite()) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "camera_z",
            "nonzero adjoint for invalid/behind-camera projection",
        ));
    }
    let q = Vector4::from_row_slice(&request.quaternion(g.source_index as usize));
    if !q.iter().all(|v| v.is_finite())
        || (!request.raw_rotation() && (q.norm_squared() - 1.0).abs() > 1e-9)
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "rotation",
            "projection VJP requires a finite unit quaternion",
        ));
    }
    let [fx, fy, cx, cy] = request.camera.intrinsics();
    let u = fx * c.x / d;
    let v = -fy * c.y / d;
    let xlo = -0.15 * f64::from(request.camera.width()) - cx;
    let xhi = 1.15 * f64::from(request.camera.width()) - cx;
    let ylo = -0.15 * f64::from(request.camera.height()) - cy;
    let yhi = 1.15 * f64::from(request.camera.height()) - cy;
    let cu = u.clamp(xlo, xhi);
    let cv = v.clamp(ylo, yhi);
    // Same hard Jacobian clamp as production tiles::project. At a kink the
    // chosen derivative is zero; finite differences avoid these boundaries.
    let mu = if u > xlo && u < xhi { 1.0 } else { 0.0 };
    let mv = if v > ylo && v < yhi { 1.0 } else { 0.0 };
    let j = SMatrix::<f64, 2, 3>::from_row_slice(&[fx / d, 0.0, cu / d, 0.0, -fy / d, cv / d]);
    let rotation = request.rotation_matrix(g.source_index as usize);
    let axes = view * rotation;
    let scales = splat.scales();
    let diagonal = Mat3::from_diagonal(&scales);
    let k = axes * diagonal;
    let b = j * k;
    // g.xy refers to the single packed off-diagonal covariance value.
    let gc = Matrix2::new(
        g.covariance[0],
        g.covariance[1] * 0.5,
        g.covariance[1] * 0.5,
        g.covariance[2],
    );
    let gb = 2.0 * gc * b;
    let gj = gb * k.transpose();
    let gk = j.transpose() * gb;
    let gr = view.transpose() * gk * diagonal;
    for axis in 0..3 {
        out.scale_log[axis] = gk.column(axis).dot(&axes.column(axis)) * scales[axis];
    }
    let d2 = d * d;
    let mut gcamera = Vec3::new(
        g.pixel[0] * fx / d + gj[(0, 2)] * mu * fx / d2,
        -g.pixel[1] * fy / d - gj[(1, 2)] * mv * fy / d2,
        (g.pixel[0] * u + g.pixel[1] * v) / d
            + (gj[(0, 0)] * fx - gj[(1, 1)] * fy
                + gj[(0, 2)] * (mu * u + cu)
                + gj[(1, 2)] * (mv * v + cv))
                / d2,
    );
    let ray_depth = c.norm();
    if !ray_depth.is_finite() || ray_depth == 0.0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "ray_depth",
            "invalid projection ray norm",
        ));
    }
    gcamera += g.ray_depth * c / ray_depth;
    let mean = view.transpose() * gcamera;
    out.mean = [mean.x, mean.y, mean.z];

    // Legacy R(q) has normalization VJP; native raw R(q) has a constant
    // identity term and no normalization. Their derivatives differ off-unit.
    let vector = Vec3::new(q[1], q[2], q[3]);
    let mut gq = Vector4::zeros();
    gq[0] = gr.dot(
        &(if request.raw_rotation() {
            2.0 * vector.cross_matrix()
        } else {
            2.0 * q[0] * Mat3::identity() + 2.0 * vector.cross_matrix()
        }),
    );
    for axis in 0..3 {
        let mut e = Vec3::zeros();
        e[axis] = 1.0;
        let dr =
            (if request.raw_rotation() { -4.0 } else { -2.0 }) * vector[axis] * Mat3::identity()
                + 2.0 * (e * vector.transpose() + vector * e.transpose())
                + 2.0 * q[0] * e.cross_matrix();
        gq[axis + 1] = gr.dot(&dr);
    }
    let tangent = if request.raw_rotation() {
        gq
    } else {
        gq - q * q.dot(&gq)
    };
    out.rotation_wxyz = [tangent[0], tangent[1], tangent[2], tangent[3]];
    let opacity = splat.opacity();
    out.opacity_logit = g.opacity * opacity * (1.0 - opacity);
    for channel in 0..3 {
        if splat.dc()[channel] * SH_C0 + 0.5 > 0.0 {
            out.dc[channel] = SH_C0 * g.color[channel];
        }
    }
    // SH0 is independent of view direction, so its mean derivative is zero.
    out.validate()?;
    Ok(out)
}
