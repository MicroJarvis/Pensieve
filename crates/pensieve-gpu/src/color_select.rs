//! Deterministic color-threshold selection.
//!
//! Stored Gaussian SH coefficients use the Brush convention.  The view vector
//! is `normalize(mean - camera_pos)`, and a zero-length vector uses `+Z` as a
//! deterministic fallback.  SH evaluation adds `0.5`, scrubs non-finite
//! values to zero, and clamps to `[-100, 100]`, exactly as Brush's projection
//! kernel does before rasterization.  The final color is clamped to `[0, 1]`.
//! `LinearRgb` compares that value directly. `Srgb` applies the standard sRGB
//! forward transfer function before comparing it.
//!
//! The distance metric is explicitly Euclidean in the selected color space.
//! A point is selected when `distance <= threshold + tolerance`, implemented
//! as the equivalent squared comparison. `tolerance` is a small linear-space
//! allowance of `8 * f32::EPSILON * (1 + threshold)` for Metal's 1-2 ULP
//! `pow`, `inverseSqrt`, and fused multiply-add differences. This keeps a
//! `0.0001` threshold from becoming a large absolute squared-distance radius
//! while making threshold-zero replay stable across CPU and Metal.

use crate::{Gpu, Managed};
use pensieve_engine::PackedGaussians;
use wgpu;

type Failure = Box<dyn std::error::Error + Send + Sync>;

const SH_C0: f32 = 0.282_094_8;
const WORKGROUP_SIZE: u32 = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ColorSpace {
    /// Compare clamped Brush output directly in linear RGB.
    LinearRgb = 0,
    /// Compare after the standard linear-to-sRGB transfer function.
    Srgb = 1,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorDistance {
    /// Sum of squared channel differences, followed by a square-root-free
    /// threshold comparison.
    Euclidean,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ShEvaluation {
    /// Evaluate only coefficient zero. This is equivalent to Degree0.
    DcOnly = 0,
    Degree0 = 1,
    Degree1 = 2,
    Degree2 = 3,
    Degree3 = 4,
}

pub type ShDegree = ShEvaluation;

impl ShEvaluation {
    pub const fn degree(self) -> usize {
        match self {
            Self::DcOnly | Self::Degree0 => 0,
            Self::Degree1 => 1,
            Self::Degree2 => 2,
            Self::Degree3 => 3,
        }
    }
    pub const fn coefficients(self) -> usize {
        let d = self.degree() + 1;
        d * d
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorSelectQuery {
    pub target: [f32; 3],
    pub threshold: f32,
    pub color_space: ColorSpace,
    pub distance: ColorDistance,
    pub sh: ShEvaluation,
    pub camera_pos: [f32; 3],
}

impl ColorSelectQuery {
    pub const fn new(
        target: [f32; 3],
        threshold: f32,
        color_space: ColorSpace,
        sh: ShEvaluation,
        camera_pos: [f32; 3],
    ) -> Self {
        Self {
            target,
            threshold,
            color_space,
            distance: ColorDistance::Euclidean,
            sh,
            camera_pos,
        }
    }

    fn validate(self, parameters: &PackedGaussians) -> Result<ValidatedQuery, ColorSelectError> {
        if !self.target.iter().all(|v| v.is_finite()) {
            return Err(ColorSelectError::NonFiniteTarget);
        }
        if !self.threshold.is_finite() || self.threshold < 0. {
            return Err(ColorSelectError::InvalidThreshold);
        }
        if !self.camera_pos.iter().all(|v| v.is_finite()) {
            return Err(ColorSelectError::InvalidCamera);
        }
        if parameters.sh_count() < self.sh.coefficients() {
            return Err(ColorSelectError::InsufficientSh {
                available: parameters.sh_count(),
                required: self.sh.coefficients(),
            });
        }
        if !matches!(self.distance, ColorDistance::Euclidean) {
            return Err(ColorSelectError::UnsupportedDistance);
        }
        let threshold_squared = self.threshold * self.threshold;
        let linear_tolerance = 8. * f32::EPSILON * (1. + self.threshold);
        let radius = self.threshold + linear_tolerance;
        let tolerance = radius * radius - threshold_squared;
        Ok(ValidatedQuery {
            query: self,
            threshold_squared,
            tolerance,
        })
    }
}

pub fn validate_query(
    parameters: &PackedGaussians,
    query: ColorSelectQuery,
) -> Result<(), ColorSelectError> {
    query.validate(parameters).map(|_| ())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSelectError {
    InvalidThreshold,
    NonFiniteTarget,
    InvalidCamera,
    DegeneratePoint(usize),
    InsufficientSh { available: usize, required: usize },
    VisibilityLength { expected: usize, actual: usize },
    UnsupportedDistance,
    StorageLimit,
}

impl std::fmt::Display for ColorSelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "color selection rejected: {self:?}")
    }
}
impl std::error::Error for ColorSelectError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayRecord {
    pub target_bits: [u32; 3],
    pub threshold_bits: u32,
    pub camera_bits: [u32; 3],
    pub color_space: ColorSpace,
    pub distance: ColorDistance,
    pub sh: ShEvaluation,
    pub rows: u32,
    pub words: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorSelection {
    rows: u32,
    words: Vec<u32>,
    count: u32,
    replay: ReplayRecord,
}

impl ColorSelection {
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn replay(&self) -> &ReplayRecord {
        &self.replay
    }
}

#[derive(Clone, Copy)]
struct ValidatedQuery {
    query: ColorSelectQuery,
    threshold_squared: f32,
    tolerance: f32,
}

fn finite_clamp(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-100., 100.)
    } else {
        0.
    }
}

fn srgb(value: f32) -> f32 {
    if value >= 1. {
        1.
    } else if value <= 0.003_130_8 {
        (12.92 * value).clamp(0., 1.)
    } else {
        (1.055 * value.powf(1. / 2.4) - 0.055).clamp(0., 1.)
    }
}

fn normalize_or_z(x: [f32; 3]) -> [f32; 3] {
    let length_squared = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    if !length_squared.is_finite() || length_squared == 0. {
        return [0., 0., 1.];
    }
    let inv = length_squared.sqrt().recip();
    [x[0] * inv, x[1] * inv, x[2] * inv]
}

fn eval_color(
    coeffs: &[f32],
    row: usize,
    sh_count: usize,
    degree: usize,
    mean: [f32; 3],
    camera: [f32; 3],
    space: ColorSpace,
) -> [f32; 3] {
    let base = row * sh_count * 3;
    let v = normalize_or_z([
        mean[0] - camera[0],
        mean[1] - camera[1],
        mean[2] - camera[2],
    ]);
    let mut color = [
        coeffs[base] * SH_C0,
        coeffs[base + 1] * SH_C0,
        coeffs[base + 2] * SH_C0,
    ];
    let add = |color: &mut [f32; 3], offset: usize, basis: f32| {
        for channel in 0..3 {
            color[channel] += coeffs[base + offset * 3 + channel] * basis;
        }
    };
    if degree >= 1 {
        add(&mut color, 1, -0.488_602_5 * v[1]);
        add(&mut color, 2, 0.488_602_5 * v[2]);
        add(&mut color, 3, -0.488_602_5 * v[0]);
    }
    if degree >= 2 {
        let z2 = v[2] * v[2];
        let f0b = -1.092_548_5 * v[2];
        let f1a = 0.546_274_24;
        let fc1 = v[0] * v[0] - v[1] * v[1];
        let fs1 = 2. * v[0] * v[1];
        add(&mut color, 4, f1a * fs1);
        add(&mut color, 5, f0b * v[1]);
        add(&mut color, 6, 0.946_174_7 * z2 - 0.315_391_57);
        add(&mut color, 7, f0b * v[0]);
        add(&mut color, 8, f1a * fc1);
        if degree >= 3 {
            let f0c = -2.285_229 * z2 + 0.457_045_8;
            let f1b = 1.445_305_7 * v[2];
            let f2a = -0.590_043_6;
            let fc2 = v[0] * fc1 - v[1] * fs1;
            let fs2 = v[0] * fs1 + v[1] * fc1;
            add(&mut color, 9, f2a * fs2);
            add(&mut color, 10, f1b * fs1);
            add(&mut color, 11, f0c * v[1]);
            add(&mut color, 12, v[2] * (1.865_881_7 * z2 - 1.119_529));
            add(&mut color, 13, f0c * v[0]);
            add(&mut color, 14, f1b * fc1);
            add(&mut color, 15, f2a * fc2);
        }
    }
    color.map(|v| {
        let linear = (finite_clamp(v + 0.5)).clamp(0., 1.);
        match space {
            ColorSpace::LinearRgb => linear,
            ColorSpace::Srgb => srgb(linear),
        }
    })
}

/// Display a projected centre using the same SH convention as color selection.
pub fn preview_srgb(model: &PackedGaussians, row: usize, camera: [f32; 3]) -> Option<[f32; 3]> {
    let t = model.transforms().as_chunks::<10>().0.get(row)?;
    let degree = match model.sh_count() {
        1 => 0,
        4 => 1,
        9 => 2,
        16 | 25 => 3,
        _ => return None,
    };
    Some(eval_color(
        model.sh(),
        row,
        model.sh_count(),
        degree,
        [t[0], t[1], t[2]],
        camera,
        ColorSpace::Srgb,
    ))
}

fn query_words(
    parameters: &PackedGaussians,
    visible: &[bool],
    validated: ValidatedQuery,
) -> Vec<u32> {
    let rows = parameters.len();
    let mut words = vec![0; rows.div_ceil(32)];
    let transforms = parameters.transforms().as_chunks::<10>().0;
    for row in 0..rows {
        if !visible[row] {
            continue;
        }
        let mean = [transforms[row][0], transforms[row][1], transforms[row][2]];
        let color = eval_color(
            parameters.sh(),
            row,
            parameters.sh_count(),
            validated.query.sh.degree(),
            mean,
            validated.query.camera_pos,
            validated.query.color_space,
        );
        let d0 = color[0] - validated.query.target[0];
        let d1 = color[1] - validated.query.target[1];
        let d2 = color[2] - validated.query.target[2];
        let distance_squared = d0 * d0 + d1 * d1 + d2 * d2;
        if distance_squared <= validated.threshold_squared + validated.tolerance {
            words[row / 32] |= 1 << (row % 32);
        }
    }
    if let Some(last) = words.last_mut() {
        *last &= tail_mask(rows);
    }
    words
}

fn tail_mask(rows: usize) -> u32 {
    if rows == 0 {
        0
    } else {
        u32::MAX >> ((32 - rows % 32) % 32)
    }
}

fn make_result(query: ColorSelectQuery, rows: usize, words: Vec<u32>) -> ColorSelection {
    ColorSelection {
        rows: rows as u32,
        count: words.iter().map(|word| word.count_ones()).sum(),
        replay: ReplayRecord {
            target_bits: query.target.map(f32::to_bits),
            threshold_bits: query.threshold.to_bits(),
            camera_bits: query.camera_pos.map(f32::to_bits),
            color_space: query.color_space,
            distance: query.distance,
            sh: query.sh,
            rows: rows as u32,
            words: words.clone(),
        },
        words,
    }
}

/// Independent scalar reference used by tests and replay verification.
pub fn select_cpu(
    parameters: &PackedGaussians,
    visible: &[bool],
    query: ColorSelectQuery,
) -> Result<ColorSelection, ColorSelectError> {
    if visible.len() != parameters.len() {
        return Err(ColorSelectError::VisibilityLength {
            expected: parameters.len(),
            actual: visible.len(),
        });
    }
    let validated = query.validate(parameters)?;
    Ok(make_result(
        query,
        parameters.len(),
        query_words(parameters, visible, validated),
    ))
}

fn buffer(
    gpu: &Gpu,
    name: &str,
    bytes: u64,
    usage: wgpu::BufferUsages,
) -> Result<Managed<wgpu::Buffer>, Failure> {
    Ok(gpu.create_buffer_kind(
        crate::AllocationKind::Editing,
        &wgpu::BufferDescriptor {
            label: Some(name),
            size: bytes.max(4),
            usage,
            mapped_at_creation: false,
        },
    )?)
}

/// Evaluate on the registered device. Validation occurs before any allocation
/// or queue write, so rejected requests leave both the ledger and bitmap state
/// untouched.
pub fn select_gpu(
    gpu: &Gpu,
    parameters: &PackedGaussians,
    visible: &[bool],
    query: ColorSelectQuery,
) -> Result<ColorSelection, Failure> {
    if visible.len() != parameters.len() {
        return Err(ColorSelectError::VisibilityLength {
            expected: parameters.len(),
            actual: visible.len(),
        }
        .into());
    }
    let validated = query.validate(parameters)?;
    let rows = parameters.len();
    if rows == 0 {
        return Ok(make_result(query, 0, Vec::new()));
    }
    let rows_u32 = u32::try_from(rows).map_err(|_| ColorSelectError::StorageLimit)?;
    let sh_count_u32 =
        u32::try_from(parameters.sh_count()).map_err(|_| ColorSelectError::StorageLimit)?;
    let bytes_for = |elements: usize| {
        u64::try_from(elements)
            .ok()
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>() as u64))
    };
    let transforms_bytes =
        bytes_for(parameters.transforms().len()).ok_or(ColorSelectError::StorageLimit)?;
    let sh_bytes = bytes_for(parameters.sh().len()).ok_or(ColorSelectError::StorageLimit)?;
    let visibility_bytes = u64::from(rows_u32)
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or(ColorSelectError::StorageLimit)?;
    let output_bytes = u64::from(rows_u32.div_ceil(32))
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or(ColorSelectError::StorageLimit)?;
    let groups = rows_u32.div_ceil(WORKGROUP_SIZE);
    let limits = gpu.handles().device().limits();
    if groups > limits.max_compute_workgroups_per_dimension
        || [
            transforms_bytes,
            sh_bytes,
            visibility_bytes,
            output_bytes,
            64,
        ]
        .into_iter()
        .any(|bytes| bytes > limits.max_storage_buffer_binding_size)
    {
        return Err(ColorSelectError::StorageLimit.into());
    }
    let transforms = buffer(
        gpu,
        "color select transforms",
        transforms_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    let sh = buffer(
        gpu,
        "color select sh",
        sh_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    let visibility = buffer(
        gpu,
        "color select visibility",
        visibility_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    let output = buffer(
        gpu,
        "color select output",
        output_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    )?;
    let staging = buffer(
        gpu,
        "color select readback",
        output_bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    )?;
    let device = gpu.handles().device();
    let queue = gpu.handles().queue();
    queue.write_buffer(
        transforms.resource(),
        0,
        bytemuck::cast_slice(parameters.transforms()),
    );
    queue.write_buffer(sh.resource(), 0, bytemuck::cast_slice(parameters.sh()));
    let visible_words: Vec<u32> = visible.iter().map(|v| u32::from(*v)).collect();
    queue.write_buffer(
        visibility.resource(),
        0,
        bytemuck::cast_slice(&visible_words),
    );
    let params = [
        validated.query.target[0].to_bits(),
        validated.query.target[1].to_bits(),
        validated.query.target[2].to_bits(),
        0_u32,
        validated.query.camera_pos[0].to_bits(),
        validated.query.camera_pos[1].to_bits(),
        validated.query.camera_pos[2].to_bits(),
        0_u32,
        validated.threshold_squared.to_bits(),
        validated.tolerance.to_bits(),
        validated.query.sh.degree() as u32,
        validated.query.color_space as u32,
        rows_u32,
        sh_count_u32,
        0_u32,
        0_u32,
    ];
    let params_buffer = buffer(
        gpu,
        "color select parameters",
        64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )?;
    queue.write_buffer(params_buffer.resource(), 0, bytemuck::cast_slice(&params));
    let pipeline = gpu.color_select.get_or_init(|| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("color select"),
            source: wgpu::ShaderSource::Wgsl(include_str!("color_select.wgsl").into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("color select"),
            layout: None,
            module: &shader,
            entry_point: Some("select"),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("color select"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: transforms.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: visibility.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: output.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: params_buffer.resource().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.clear_buffer(output.resource(), 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(output.resource(), 0, staging.resource(), 0, output_bytes);
    let submission = gpu.handles().submit_tracked(vec![encoder.finish()], || {});
    let raw = staging.resource();
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    gpu.handles().wait(Some(submission))?;
    rx.try_recv()??;
    let words = bytemuck::cast_slice(&raw.get_mapped_range(..)?).to_vec();
    raw.unmap();
    let mut words = words;
    if let Some(last) = words.last_mut() {
        *last &= tail_mask(rows);
    }
    Ok(make_result(query, rows, words))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> PackedGaussians {
        let mut transforms = Vec::new();
        let mut sh = Vec::new();
        let mut opacity = Vec::new();
        for row in 0..65 {
            transforms.extend([row as f32, 0., 1., 1., 0., 0., 0., 0., 0., 0.]);
            let mut coeffs = [0.; 48];
            coeffs[..3].copy_from_slice(&[0.5 / SH_C0; 3]);
            coeffs[6 + 2] = 1.;
            sh.extend(coeffs);
            opacity.push(0.);
        }
        PackedGaussians::from_parts(65, 16, transforms, sh, opacity).unwrap()
    }

    #[test]
    fn cpu_boundary_tail_and_invalid_queries() {
        let model = model();
        let visible = vec![true; model.len()];
        let query = ColorSelectQuery::new(
            [1.; 3],
            0.,
            ColorSpace::LinearRgb,
            ShEvaluation::DcOnly,
            [0.; 3],
        );
        let selected = select_cpu(&model, &visible, query).unwrap();
        assert_eq!(selected.words().last().unwrap() & !1, 0);
        assert_eq!(selected.count(), 65);
        assert_eq!(
            selected.replay(),
            &select_cpu(&model, &visible, query)
                .unwrap()
                .replay()
                .clone()
        );
        for threshold in [-1., f32::NAN, f32::INFINITY] {
            assert_eq!(
                validate_query(
                    &model,
                    ColorSelectQuery::new(
                        [0.; 3],
                        threshold,
                        ColorSpace::LinearRgb,
                        ShEvaluation::Degree3,
                        [0.; 3]
                    )
                ),
                Err(ColorSelectError::InvalidThreshold)
            );
        }
        assert_eq!(
            validate_query(
                &model,
                ColorSelectQuery::new(
                    [f32::NAN; 3],
                    0.,
                    ColorSpace::LinearRgb,
                    ShEvaluation::Degree0,
                    [0.; 3]
                )
            ),
            Err(ColorSelectError::NonFiniteTarget)
        );
    }

    #[test]
    fn camera_changes_high_order_color() {
        let model = model();
        let visible = vec![true; model.len()];
        let a = ColorSelectQuery::new(
            [1., 1., 1.],
            0.01,
            ColorSpace::LinearRgb,
            ShEvaluation::Degree1,
            [0., 0., 0.],
        );
        let b = ColorSelectQuery::new(
            [1., 1., 1.],
            0.01,
            ColorSpace::LinearRgb,
            ShEvaluation::Degree1,
            [0., 0., 2.],
        );
        assert_ne!(
            select_cpu(&model, &visible, a).unwrap().words(),
            select_cpu(&model, &visible, b).unwrap().words()
        );
    }
}
