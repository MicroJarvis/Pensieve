//! Deterministic selection by user-visible Gaussian opacity.
//!
//! Stored values are raw opacity logits. The public value is the numerically
//! stable sigmoid described by [`sigmoid`]. NaN logits are scrubbed to zero
//! opacity. Positive and negative infinity map to one and zero respectively.
//! Queries include both endpoints and four adjacent f32 values on each side.

use crate::{Gpu, Managed};
use pensieve_engine::PackedGaussians;
use wgpu;

type Failure = Box<dyn std::error::Error + Send + Sync>;
const WORKGROUP_SIZE: u32 = 64;

/// A closed opacity interval with four outward f32 steps of tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpacitySelectQuery {
    pub min: f32,
    pub max: f32,
}

impl OpacitySelectQuery {
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpacitySelectError {
    InvalidInterval,
    VisibilityLength { expected: usize, actual: usize },
    StorageLimit,
}

impl std::fmt::Display for OpacitySelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "opacity selection rejected: {self:?}")
    }
}
impl std::error::Error for OpacitySelectError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpacityReplay {
    pub min_bits: u32,
    pub max_bits: u32,
    pub rows: u32,
    pub words: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpacitySelection {
    rows: u32,
    words: Vec<u32>,
    count: u32,
    replay: OpacityReplay,
}

impl OpacitySelection {
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn replay(&self) -> &OpacityReplay {
        &self.replay
    }
}

/// Numerically stable opacity conversion from the raw stored logit.
///
/// The nonnegative branch is `1 / (1 + exp(-x))`. The negative branch is
/// `e / (1 + e)` with `e = exp(x)`. NaN maps to opacity zero and can match
/// an interval containing zero. Infinities retain their zero and one limits.
pub fn sigmoid(logit: f32) -> f32 {
    if logit.is_nan() {
        0.0
    } else if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let e = logit.exp();
        // Metal fast-math flushes subnormal exponentials to zero. Canonicalize
        // them here as well so CPU and GPU retain identical boundary bits.
        if e < f32::MIN_POSITIVE {
            0.0
        } else {
            // A rounded f32 denominator can reverse adjacent values near
            // -ln(2). Round the quotient only once to preserve monotonicity.
            let e = f64::from(e);
            (e / (1.0 + e)) as f32
        }
    }
}

/// Alias used by callers that want to make the CPU reference explicit.
pub fn sigmoid_cpu(logit: f32) -> f32 {
    sigmoid(logit)
}

/// Descriptive alias for callers working in terms of user-visible opacity.
pub fn opacity_from_logit(logit: f32) -> f32 {
    sigmoid(logit)
}

fn validate_query(query: OpacitySelectQuery) -> Result<(), OpacitySelectError> {
    if !query.min.is_finite()
        || !query.max.is_finite()
        || query.min < 0.0
        || query.max > 1.0
        || query.min > query.max
    {
        return Err(OpacitySelectError::InvalidInterval);
    }
    Ok(())
}

pub fn validate(query: OpacitySelectQuery) -> Result<(), OpacitySelectError> {
    validate_query(query)
}

fn lower_bound(value: f32) -> f32 {
    f32::from_bits(value.abs().to_bits().saturating_sub(4))
}

fn upper_bound(value: f32) -> f32 {
    f32::from_bits(
        value
            .abs()
            .to_bits()
            .saturating_add(4)
            .min(1.0f32.to_bits()),
    )
}

fn within_interval(opacity: f32, query: OpacitySelectQuery) -> bool {
    opacity >= lower_bound(query.min) && opacity <= upper_bound(query.max)
}

// Find the first logit whose scalar opacity reaches the requested boundary.
// Negative encodings are inverted and positive encodings have their sign bit
// flipped, so the key interval [-inf, +inf] is sorted and contains no NaNs.
// This costs at most 32 scalar probes per endpoint, independent of row count.
// The shader only needs these keys where native exp rounding can change a hit.
fn first_logit_key(bound: f32) -> u32 {
    let mut low = !f32::NEG_INFINITY.to_bits();
    let mut high = (f32::INFINITY.to_bits() ^ (1 << 31)) + 1;
    while low < high {
        let mid = low.midpoint(high);
        let bits = if mid < 1 << 31 { !mid } else { mid ^ (1 << 31) };
        if sigmoid(f32::from_bits(bits)) < bound {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

fn tail_mask(rows: usize) -> u32 {
    if rows == 0 {
        0
    } else {
        u32::MAX >> ((32 - rows % 32) % 32)
    }
}

fn make_result(query: OpacitySelectQuery, rows: usize, words: Vec<u32>) -> OpacitySelection {
    OpacitySelection {
        rows: rows as u32,
        count: words.iter().map(|word| word.count_ones()).sum(),
        replay: OpacityReplay {
            min_bits: query.min.to_bits(),
            max_bits: query.max.to_bits(),
            rows: rows as u32,
            words: words.clone(),
        },
        words,
    }
}

/// Independent scalar reference used for replay and GPU comparison.
pub fn select_cpu(
    parameters: &PackedGaussians,
    visible: &[bool],
    query: OpacitySelectQuery,
) -> Result<OpacitySelection, OpacitySelectError> {
    if visible.len() != parameters.len() {
        return Err(OpacitySelectError::VisibilityLength {
            expected: parameters.len(),
            actual: visible.len(),
        });
    }
    validate_query(query)?;
    let mut words = vec![0; parameters.len().div_ceil(32)];
    for (row, &logit) in parameters.opacity_logits().iter().enumerate() {
        if visible[row] {
            let opacity = sigmoid(logit);
            if within_interval(opacity, query) {
                words[row / 32] |= 1 << (row % 32);
            }
        }
    }
    if let Some(last) = words.last_mut() {
        *last &= tail_mask(parameters.len());
    }
    Ok(make_result(query, parameters.len(), words))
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

fn check_limits(
    limits: &wgpu::Limits,
    groups: u32,
    sizes: [u64; 4],
) -> Result<(), OpacitySelectError> {
    if groups > limits.max_compute_workgroups_per_dimension
        || sizes
            .into_iter()
            .any(|bytes| bytes > limits.max_storage_buffer_binding_size)
    {
        return Err(OpacitySelectError::StorageLimit);
    }
    Ok(())
}

/// Evaluate opacity on the registered device. All validation and device-limit
/// checks happen before the first allocation or queue write.
pub fn select_gpu(
    gpu: &Gpu,
    parameters: &PackedGaussians,
    visible: &[bool],
    query: OpacitySelectQuery,
) -> Result<OpacitySelection, Failure> {
    if visible.len() != parameters.len() {
        return Err(OpacitySelectError::VisibilityLength {
            expected: parameters.len(),
            actual: visible.len(),
        }
        .into());
    }
    validate_query(query)?;
    let rows = parameters.len();
    if rows == 0 {
        return Ok(make_result(query, 0, Vec::new()));
    }
    let rows_u32 = u32::try_from(rows).map_err(|_| OpacitySelectError::StorageLimit)?;
    let bytes_for = |elements: usize| {
        u64::try_from(elements)
            .ok()
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>() as u64))
    };
    let logits_bytes =
        bytes_for(parameters.opacity_logits().len()).ok_or(OpacitySelectError::StorageLimit)?;
    let visibility_bytes = u64::from(rows_u32)
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or(OpacitySelectError::StorageLimit)?;
    let output_bytes = u64::from(rows_u32.div_ceil(32))
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or(OpacitySelectError::StorageLimit)?;
    let groups = rows_u32.div_ceil(WORKGROUP_SIZE);
    check_limits(
        &gpu.handles().device().limits(),
        groups,
        [logits_bytes, visibility_bytes, output_bytes, 32],
    )?;

    let logits = buffer(
        gpu,
        "opacity select logits",
        logits_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    let visibility = buffer(
        gpu,
        "opacity select visibility",
        visibility_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    let output = buffer(
        gpu,
        "opacity select output",
        output_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    )?;
    let staging = buffer(
        gpu,
        "opacity select readback",
        output_bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    )?;
    let params = buffer(
        gpu,
        "opacity select parameters",
        32,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )?;
    let device = gpu.handles().device();
    let queue = gpu.handles().queue();
    queue.write_buffer(
        logits.resource(),
        0,
        bytemuck::cast_slice(parameters.opacity_logits()),
    );
    let visible_words: Vec<u32> = visible.iter().map(|v| u32::from(*v)).collect();
    queue.write_buffer(
        visibility.resource(),
        0,
        bytemuck::cast_slice(&visible_words),
    );
    // Validated endpoints are nonnegative. Remove the sign of -0 only
    // for arithmetic and keep the original query bits for replay.
    let params_data = [
        query.min.abs().to_bits(),
        query.max.abs().to_bits(),
        rows_u32,
        first_logit_key(lower_bound(query.min)),
        first_logit_key(upper_bound(query.max).next_up()),
        tail_mask(rows),
        0,
        0,
    ];
    queue.write_buffer(params.resource(), 0, bytemuck::cast_slice(&params_data));
    let pipeline = gpu.opacity_select.get_or_init(|| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("opacity select"),
            source: wgpu::ShaderSource::Wgsl(include_str!("opacity_select.wgsl").into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("opacity select"),
            layout: None,
            module: &shader,
            entry_point: Some("select"),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("opacity select"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: logits.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: visibility.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params.resource().as_entire_binding(),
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

    #[test]
    fn binding_and_dispatch_limits_are_inclusive_and_independent() {
        let limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 2,
            max_storage_buffer_binding_size: 512,
            ..Default::default()
        };
        let sizes = [512, 512, 16, 32];
        assert_eq!(check_limits(&limits, 2, sizes), Ok(()));
        assert_eq!(
            check_limits(&limits, 3, sizes),
            Err(OpacitySelectError::StorageLimit)
        );
        for i in 0..sizes.len() {
            let mut larger = sizes;
            larger[i] = 513;
            assert_eq!(
                check_limits(&limits, 2, larger),
                Err(OpacitySelectError::StorageLimit)
            );
        }
    }

    #[test]
    fn adjacent_logits_do_not_reverse_at_a_rounded_denominator() {
        let x = -0.693_147_36_f32;
        assert!(sigmoid(x) <= sigmoid(x.next_up()));
    }

    #[test]
    fn sigmoid_boundaries_and_interval_validation() {
        assert_eq!(sigmoid(f32::NAN), 0.0);
        assert_eq!(sigmoid(f32::NEG_INFINITY), 0.0);
        assert_eq!(sigmoid(f32::INFINITY), 1.0);
        assert_eq!(sigmoid(0.0), 0.5);
        assert!(sigmoid(-1000.0) >= 0.0);
        assert!(sigmoid(1000.0) <= 1.0);
        for query in [
            OpacitySelectQuery::new(-0.1, 0.5),
            OpacitySelectQuery::new(0.5, 1.1),
            OpacitySelectQuery::new(0.6, 0.5),
            OpacitySelectQuery::new(f32::NAN, 1.0),
            OpacitySelectQuery::new(0.0, f32::INFINITY),
        ] {
            assert_eq!(validate(query), Err(OpacitySelectError::InvalidInterval));
        }
    }
}
