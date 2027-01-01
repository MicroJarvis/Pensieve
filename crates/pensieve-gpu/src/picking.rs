//! Query-local composition of depth-ordered Brush projections. Both GPU
//! click dispatches share a bitset. Rectangle selection reads a compact winner bitmap.
use crate::Gpu;
mod scene;
use pensieve_scene::{AssetId, SceneNodeId, StablePointId};
pub use scene::ScenePass;
use wgpu::*;

type Failure = Box<dyn std::error::Error + Send + Sync>;
// picking.wgsl packs occupancy into T and the Brush cutoff into T*alpha.
const FLAG: u32 = 1 << 31;
const HIT_BYTES: u64 = 9 * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    origin: [u32; 2],
    extent: [u32; 2],
    slots: u32,
    frame_bytes: u64,
}

impl Region {
    /// Physical, half-open rectangle. Limit both absolute work and its
    /// readback cost relative to a single RGBA8 attachment.
    pub fn new(size: [u32; 2], origin: [u32; 2], extent: [u32; 2], slots: u32) -> Option<Self> {
        let pixels = extent[0].checked_mul(extent[1])?;
        let frame_bytes = (u64::from(size[0]) * u64::from(size[1])).checked_mul(4)?;
        if !(1..=4096).contains(&pixels)
            || !(1..=64).contains(&slots)
            || origin[0].checked_add(extent[0])? > size[0]
            || origin[1].checked_add(extent[1])? > size[1]
        {
            return None;
        }
        let region = Self {
            origin,
            extent,
            slots,
            frame_bytes,
        };
        (region.bytes() <= frame_bytes / 16).then_some(region)
    }

    /// Build a local query from an arbitrary half-open rectangle. Coordinates
    /// outside the viewport are clipped before allocation, and degenerate
    /// rectangles are rejected without touching the GPU.
    pub fn clipped(size: [u32; 2], min: [i64; 2], max: [i64; 2], slots: u32) -> Option<Self> {
        let lo = [min[0].max(0), min[1].max(0)];
        let hi = [
            max[0].min(i64::from(size[0])),
            max[1].min(i64::from(size[1])),
        ];
        if hi[0] <= lo[0] || hi[1] <= lo[1] {
            return None;
        }
        Self::new(
            size,
            [u32::try_from(lo[0]).ok()?, u32::try_from(lo[1]).ok()?],
            [
                u32::try_from(hi[0] - lo[0]).ok()?,
                u32::try_from(hi[1] - lo[1]).ok()?,
            ],
            slots,
        )
    }

    pub fn origin(self) -> [u32; 2] {
        self.origin
    }

    pub fn extent(self) -> [u32; 2] {
        self.extent
    }

    fn pixels(self) -> u32 {
        self.extent[0] * self.extent[1]
    }

    fn bytes(self) -> u64 {
        u64::from(self.pixels() * self.slots) * HIT_BYTES
    }

    pub fn empty(self) -> Picks {
        Picks {
            pixels: vec![Vec::new(); self.pixels() as usize],
            metrics: Metrics {
                projected: 0,
                readback_bytes: 0,
                frame_bytes: self.frame_bytes,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Identity {
    pub asset: AssetId,
    pub instance: SceneNodeId,
    pub stable_id: StablePointId,
    pub depth: f32,
}

impl Identity {
    /// Near first. The reported FP32 axial depth, then two persistent IDs.
    pub fn depth_order(&self, other: &Self) -> std::cmp::Ordering {
        self.depth
            .total_cmp(&other.depth)
            .then(self.instance.cmp(&other.instance))
            .then(self.stable_id.cmp(&other.stable_id))
    }

    fn words(self) -> [u32; 7] {
        let [a, i, p] = [self.asset.0, self.instance.0, self.stable_id.0];
        [
            a as u32,
            (a >> 32) as u32,
            i as u32,
            (i >> 32) as u32,
            p as u32,
            (p >> 32) as u32,
            self.depth.to_bits(),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub id: Identity,
    /// Incoming transmittance, before this Gaussian.
    pub transmittance: f32,
    /// Raw T*alpha, including samples excluded from color compositing.
    pub contribution: f32,
    /// This sample or an earlier one reached the Brush cutoff (next T <= 1e-4).
    pub occluded: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Metrics {
    pub projected: u32,
    pub readback_bytes: u64,
    pub frame_bytes: u64,
}

#[derive(Debug, PartialEq)]
pub struct Picks {
    /// Row-major pixels within the rectangle, each nearest first.
    pub pixels: Vec<Vec<Hit>>,
    pub metrics: Metrics,
}

/// The caller keeps the CubeCL resource lease alive across both dispatches.
pub fn composite(
    gpu: &Gpu,
    region: Region,
    projection: BindGroupEntry<'_>,
    rows: &[Identity],
) -> Result<Picks, Failure> {
    let count = u32::try_from(rows.len())?;
    let handles = gpu.handles();
    let device = handles.device();
    let limit = device.limits();
    let groups = count.div_ceil(32 * 64);
    let projection_size = u64::from(count) * 36;
    if count == 0
        || groups > limit.max_compute_workgroups_per_dimension
        || projection_size.max(region.bytes()) > limit.max_storage_buffer_binding_size
        || projection.binding != 0
        || !matches!(&projection.resource, BindingResource::Buffer(b) if b.size == BufferSize::new(projection_size))
    {
        return Err("invalid picking projection or storage limit".into());
    }
    let buffer = |name, size, usage| {
        gpu.create_buffer_kind(
            crate::AllocationKind::Editing,
            &BufferDescriptor {
                label: Some(name),
                size,
                usage,
                mapped_at_creation: false,
            },
        )
    };
    let [x, y] = region.origin;
    let [w, h] = region.extent;
    let params = buffer(
        "pick region",
        24,
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    )?;
    let bits = buffer(
        "pick candidates",
        u64::from(count.div_ceil(32)) * 4,
        BufferUsages::STORAGE,
    )?;
    let ids = buffer(
        "pick identities",
        u64::from(count) * 28,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    )?;
    let output = buffer(
        "pick hits",
        region.bytes(),
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    )?;
    let staging = buffer(
        "pick readback",
        region.bytes(),
        BufferUsages::COPY_DST | BufferUsages::MAP_READ,
    )?;
    handles.queue().write_buffer(
        params.resource(),
        0,
        bytemuck::cast_slice(&[x, y, w, h, region.slots, count]),
    );
    let words: Vec<_> = rows.iter().map(|r| r.words()).collect();
    handles
        .queue()
        .write_buffer(ids.resource(), 0, bytemuck::cast_slice(&words));

    let [bounds, composite] = pipelines(gpu);
    let entries = [
        projection,
        BindGroupEntry {
            binding: 1,
            resource: params.resource().as_entire_binding(),
        },
        BindGroupEntry {
            binding: 2,
            resource: bits.resource().as_entire_binding(),
        },
        BindGroupEntry {
            binding: 3,
            resource: ids.resource().as_entire_binding(),
        },
        BindGroupEntry {
            binding: 4,
            resource: output.resource().as_entire_binding(),
        },
    ];
    let mut encoder = device.create_command_encoder(&Default::default());
    // Each pixel writes a contiguous prefix. Clear the occupancy bits of unused slots.
    encoder.clear_buffer(output.resource(), 0, None);
    for (pipeline, bindings, nx, ny) in [
        (bounds, 3, groups, 1),
        (composite, 5, w.div_ceil(8), h.div_ceil(8)),
    ] {
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("pick inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries[..bindings],
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(nx, ny, 1);
    }
    let mapped = staging.resource();
    encoder.copy_buffer_to_buffer(output.resource(), 0, mapped, 0, region.bytes());
    let submission = handles.queue().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    mapped.map_async(MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    handles.wait(Some(submission))?;
    rx.try_recv()??;
    let data = mapped.get_mapped_range(..)?;
    let readback_bytes = data.len() as u64;
    assert_eq!(readback_bytes, region.bytes());
    assert!(readback_bytes <= region.frame_bytes / 16);
    let mut result = region.empty();
    result.metrics.projected = count;
    result.metrics.readback_bytes = readback_bytes;
    for (pixel, bytes) in result
        .pixels
        .iter_mut()
        .zip(data.chunks_exact(region.slots as usize * HIT_BYTES as usize))
    {
        for record in bytes.as_chunks::<{ HIT_BYTES as usize }>().0 {
            let [a, ah, i, ih, p, ph, z, t, c] = bytemuck::pod_read_unaligned::<[u32; 9]>(record);
            if t & FLAG == 0 {
                break;
            }
            let join = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
            pixel.push(Hit {
                id: Identity {
                    asset: AssetId(join(a, ah)),
                    instance: SceneNodeId(join(i, ih)),
                    stable_id: StablePointId(join(p, ph)),
                    depth: f32::from_bits(z),
                },
                transmittance: f32::from_bits(t & !FLAG),
                contribution: f32::from_bits(c & !FLAG),
                occluded: c & FLAG != 0,
            });
        }
    }
    drop(data);
    mapped.unmap();
    Ok(result)
}

/// Reduce sparse, depth-ordered center stacks, without allocating any
/// viewport-sized attachment or a per-pixel hit table. Each cell is
/// [x, y, first, end) in the projection. Read one bit per projected row.
pub fn rectangle_winners(
    gpu: &Gpu,
    projection: BindGroupEntry<'_>,
    cells: &[[u32; 4]],
    dominant: bool,
    threshold: f32,
) -> Result<Vec<u32>, Failure> {
    center_winners(gpu, projection, cells, dominant, threshold, None)
}

/// One row index (or cell.end for a miss) per occupied brush cell.
/// Rows outside the sweep still attenuate the deeper candidates.
pub fn brush_winners(
    gpu: &Gpu,
    projection: BindGroupEntry<'_>,
    cells: &[[u32; 4]],
    dominant: bool,
    threshold: f32,
    mask: &[[u32; 4]],
) -> Result<Vec<u32>, Failure> {
    center_winners(gpu, projection, cells, dominant, threshold, Some(mask))
}

fn center_winners(
    gpu: &Gpu,
    projection: BindGroupEntry<'_>,
    cells: &[[u32; 4]],
    dominant: bool,
    threshold: f32,
    brush_mask: Option<&[[u32; 4]]>,
) -> Result<Vec<u32>, Failure> {
    use crate::selection::{buffer, read, staging};
    let device = gpu.handles().device();
    let limits = device.limits();
    let mut rows = 0;
    for &[_, _, start, end] in cells {
        if start != rows || end <= start {
            return Err("invalid rectangle partition".into());
        }
        rows = end;
    }
    let count = u32::try_from(cells.len())?;
    if let Some(mask) = brush_mask
        && (count > 4096 || mask.len() != rows.div_ceil(128) as usize)
    {
        return Err("invalid brush partition".into());
    }
    let projection_bytes = u64::from(rows) * 36;
    let limit = limits.max_compute_workgroups_per_dimension;
    let groups = u32::try_from(cells.len())?.div_ceil(64);
    if groups == 0
        || groups.div_ceil(limit) > limit
        || projection_bytes > limits.max_storage_buffer_binding_size
        || projection.binding != 0
        || !matches!(&projection.resource, BindingResource::Buffer(b) if b.size == BufferSize::new(projection_bytes))
    {
        return Err("invalid rectangle projection or device limit".into());
    }
    // Packed vec4 words follow the cell table only for brush queries.
    let mask = brush_mask.unwrap_or_default();
    let input = buffer(
        gpu,
        "rectangle cells",
        16 + (cells.len() + mask.len()) as u64 * 16,
        BufferUsages::STORAGE,
        true,
    )?;
    {
        let mut data = input.resource().get_mapped_range_mut(..)?;
        data.slice(..16).copy_from_slice(bytemuck::cast_slice(&[
            u32::from(dominant),
            threshold.to_bits(),
            count,
            u32::from(brush_mask.is_some()),
        ]));
        let end = 16 + cells.len() * 16;
        data.slice(16..end)
            .copy_from_slice(bytemuck::cast_slice(cells));
        if !mask.is_empty() {
            data.slice(end..)
                .copy_from_slice(bytemuck::cast_slice(mask));
        }
    }
    input.resource().unmap();
    let bytes = u64::from(if brush_mask.is_some() {
        count
    } else {
        rows.div_ceil(32)
    }) * 4;
    let output = buffer(
        gpu,
        "rectangle winners",
        bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        false,
    )?;
    let mapped = staging(gpu, bytes)?;
    let pipeline = gpu.rectangle.get_or_init(|| {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("rectangle picking"),
            source: ShaderSource::Wgsl(include_str!("picking.wgsl").into()),
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rectangle"),
            layout: None,
            module: &shader,
            entry_point: Some("rectangle"),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("rectangle inputs"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            projection,
            BindGroupEntry {
                binding: 5,
                resource: input.resource().as_entire_binding(),
            },
            BindGroupEntry {
                binding: 6,
                resource: output.resource().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.clear_buffer(output.resource(), 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.min(limit), groups.div_ceil(limit), 1);
    }
    encoder.copy_buffer_to_buffer(output.resource(), 0, mapped.resource(), 0, bytes);
    read(gpu, encoder, mapped, (input, output))
}

/// Select projected centers inside an even-odd polygon. The sparse cell
/// partition is the same one used by rectangle selection, while the polygon
/// test runs on the GPU against the exact projected center. Through writes all
/// matching rows and therefore has no slot limit.
pub fn lasso_winners(
    gpu: &Gpu,
    projection: BindGroupEntry<'_>,
    cells: &[[u32; 4]],
    vertices: &[[f32; 2]],
    dominant: bool,
    through: bool,
    threshold: f32,
) -> Result<Vec<u32>, Failure> {
    use crate::selection::{buffer, read, staging};
    if vertices.len() < 3
        || vertices.iter().flatten().any(|v| !v.is_finite())
        || !polygon_has_non_collinear_vertices(vertices)
        || !polygon_has_even_odd_interior(vertices)
    {
        return Err("invalid lasso polygon".into());
    }
    let device = gpu.handles().device();
    let limits = device.limits();
    let mut rows = 0;
    for &[_, _, start, end] in cells {
        if start != rows || end <= start {
            return Err("invalid lasso partition".into());
        }
        rows = end;
    }
    if rows == 0 {
        return Ok(Vec::new());
    }
    let projection_bytes = u64::from(rows) * 36;
    let groups = u32::try_from(cells.len())?.div_ceil(64);
    let polygon_bytes = 8u64
        .checked_add(
            u64::try_from(vertices.len())?
                .checked_mul(8)
                .ok_or("lasso size overflow")?,
        )
        .ok_or("lasso size overflow")?;
    if groups == 0
        || groups.div_ceil(limits.max_compute_workgroups_per_dimension)
            > limits.max_compute_workgroups_per_dimension
        || projection_bytes > limits.max_storage_buffer_binding_size
        || polygon_bytes > limits.max_storage_buffer_binding_size
        || projection.binding != 0
        || !matches!(&projection.resource, BindingResource::Buffer(b) if b.size == BufferSize::new(projection_bytes))
    {
        return Err("invalid lasso projection or device limit".into());
    }
    let input = buffer(
        gpu,
        "lasso cells",
        16 + cells.len() as u64 * 16,
        BufferUsages::STORAGE,
        true,
    )?;
    {
        let mut data = input.resource().get_mapped_range_mut(..)?;
        data.slice(..16).copy_from_slice(bytemuck::cast_slice(&[
            u32::from(dominant),
            u32::from(through),
            threshold.to_bits(),
            0,
        ]));
        data.slice(16..)
            .copy_from_slice(bytemuck::cast_slice(cells));
    }
    input.resource().unmap();
    let polygon = buffer(
        gpu,
        "lasso polygon",
        polygon_bytes,
        BufferUsages::STORAGE,
        true,
    )?;
    {
        let mut data = polygon.resource().get_mapped_range_mut(..)?;
        data.slice(..8)
            .copy_from_slice(bytemuck::cast_slice(&[u32::try_from(vertices.len())?, 0]));
        data.slice(8..)
            .copy_from_slice(bytemuck::cast_slice(vertices));
    }
    polygon.resource().unmap();
    let bytes = u64::from(rows.div_ceil(32)) * 4;
    let output = buffer(
        gpu,
        "lasso winners",
        bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        false,
    )?;
    let mapped = staging(gpu, bytes)?;
    let pipeline = gpu.lasso.get_or_init(|| {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("lasso picking"),
            source: ShaderSource::Wgsl(include_str!("picking.wgsl").into()),
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("lasso"),
            layout: None,
            module: &shader,
            entry_point: Some("lasso"),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("lasso inputs"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            projection,
            BindGroupEntry {
                binding: 5,
                resource: input.resource().as_entire_binding(),
            },
            BindGroupEntry {
                binding: 6,
                resource: output.resource().as_entire_binding(),
            },
            BindGroupEntry {
                binding: 7,
                resource: polygon.resource().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.clear_buffer(output.resource(), 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(
            groups.min(limits.max_compute_workgroups_per_dimension),
            groups.div_ceil(limits.max_compute_workgroups_per_dimension),
            1,
        );
    }
    encoder.copy_buffer_to_buffer(output.resource(), 0, mapped.resource(), 0, bytes);
    read(gpu, encoder, mapped, (input, polygon, output))
}

fn polygon_has_non_collinear_vertices(vertices: &[[f32; 2]]) -> bool {
    let Some(first) = vertices.first().copied() else {
        return false;
    };
    let Some(second) = vertices.iter().copied().find(|point| *point != first) else {
        return false;
    };
    vertices.iter().copied().any(|point| {
        (second[0] - first[0]) * (point[1] - first[1])
            - (second[1] - first[1]) * (point[0] - first[0])
            != 0.0
    })
}

fn polygon_has_even_odd_interior(vertices: &[[f32; 2]]) -> bool {
    for i in 0..vertices.len() {
        let a = vertices[i];
        let b = vertices[(i + 1) % vertices.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let length = dx.hypot(dy);
        if length == 0.0 {
            continue;
        }
        let midpoint = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let normal = [-dy / length, dx / length];
        for fraction in [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8] {
            let offset = length * fraction;
            for sign in [-1.0, 1.0] {
                let point = [
                    midpoint[0] + normal[0] * offset * sign,
                    midpoint[1] + normal[1] * offset * sign,
                ];
                if polygon_contains_unchecked(vertices, point)
                    && !polygon_on_boundary(vertices, point)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn polygon_contains_unchecked(vertices: &[[f32; 2]], point: [f32; 2]) -> bool {
    let mut inside = false;
    for i in 0..vertices.len() {
        let (lo, hi) = ordered_edge(vertices[i], vertices[(i + 1) % vertices.len()]);
        let cross = (hi[0] - lo[0]) * (point[1] - lo[1]) - (hi[1] - lo[1]) * (point[0] - lo[0]);
        let within = point[0] >= lo[0].min(hi[0])
            && point[0] <= lo[0].max(hi[0])
            && point[1] >= lo[1].min(hi[1])
            && point[1] <= lo[1].max(hi[1]);
        if cross == 0.0 && within {
            return true;
        }
        if lo[1] <= point[1] && point[1] < hi[1] {
            let x = lo[0] + (point[1] - lo[1]) * (hi[0] - lo[0]) / (hi[1] - lo[1]);
            if point[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

fn polygon_on_boundary(vertices: &[[f32; 2]], point: [f32; 2]) -> bool {
    (0..vertices.len()).any(|i| {
        let a = vertices[i];
        let b = vertices[(i + 1) % vertices.len()];
        let cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]);
        cross == 0.0
            && point[0] >= a[0].min(b[0])
            && point[0] <= a[0].max(b[0])
            && point[1] >= a[1].min(b[1])
            && point[1] <= a[1].max(b[1])
    })
}

fn ordered_edge(a: [f32; 2], b: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    if (a[1], a[0]) <= (b[1], b[0]) {
        (a, b)
    } else {
        (b, a)
    }
}

#[test]
fn clipped_regions_normalize_edges_and_reject_empty() {
    let size = [640, 480];
    assert_eq!(
        Region::clipped(size, [-4, -3], [8, 7], 1).map(|r| (r.origin(), r.extent())),
        Some(([0, 0], [8, 7]))
    );
    assert_eq!(
        Region::clipped(size, [632, 474], [700, 500], 1).map(|r| (r.origin(), r.extent())),
        Some(([632, 474], [8, 6]))
    );
    assert!(Region::clipped(size, [640, 0], [641, 1], 1).is_none());
    assert!(Region::clipped(size, [0, 0], [0, 4], 1).is_none());
}

#[test]
fn reject_overflow_and_frame_sized_queries() {
    let size = [640, 480];
    for (origin, extent, k) in [
        ([0, 0], [1, 0], 4),
        ([640, 0], [1, 1], 4),
        ([u32::MAX, 0], [2, 1], 4),
        ([0, 0], size, 1),
        ([0, 0], [64, 64], 1),
        ([0, 0], [1, 1], 0),
        ([0, 0], [1, 1], 65),
    ] {
        assert!(Region::new(size, origin, extent, k).is_none());
    }
}

#[test]
fn lasso_polygon_validation_preserves_even_odd_bowties() {
    let bowtie = [[200., 40.], [280., 40.], [200., 120.], [280., 120.]];
    assert!(polygon_has_non_collinear_vertices(&bowtie));
    assert!(polygon_has_even_odd_interior(&bowtie));
    assert!(polygon_contains_unchecked(&bowtie, [240., 60.]));
    assert!(polygon_contains_unchecked(&bowtie, [240., 100.]));

    let retraced = [[0., 0.], [10., 0.], [0., 0.], [0., 10.], [0., 0.]];
    assert!(polygon_has_non_collinear_vertices(&retraced));
    assert!(!polygon_has_even_odd_interior(&retraced));
}

#[test]
fn lasso_polygon_edge_rule_is_winding_symmetric() {
    let ccw = [[100.3, 40.7], [213.9, 131.1], [100.3, 131.1]];
    let mut cw = ccw;
    cw.reverse();
    for point in [
        [100.3, 40.7],
        [138.16667, 70.833336],
        [150., 100.],
        [220., 80.],
    ] {
        assert_eq!(
            polygon_contains_unchecked(&ccw, point),
            polygon_contains_unchecked(&cw, point)
        );
    }
}

fn pipelines(gpu: &Gpu) -> &[ComputePipeline; 2] {
    let device = gpu.handles().device();
    gpu.picking.get_or_init(|| {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("pick footprints"),
            source: ShaderSource::Wgsl(include_str!("picking.wgsl").into()),
        });
        ["bounds", "composite"].map(|name| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        })
    })
}
