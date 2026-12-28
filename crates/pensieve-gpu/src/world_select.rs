//! Shared represented world coordinates and bitmap compute pass.
use crate::{
    Gpu,
    selection::{buffer, read, staging},
};
use pensieve_engine::PackedGaussians;
use pensieve_scene::InstanceState;
use wgpu::*;

type Failure = Box<dyn std::error::Error + Send + Sync>;

pub(super) fn positions<'a, E>(
    points: &'a PackedGaussians,
    visible: &'a [bool],
    state: InstanceState,
    length_error: E,
) -> Result<impl ExactSizeIterator<Item = Option<[f64; 3]>> + 'a, E> {
    if visible.len() != points.len() {
        return Err(length_error);
    }
    let matrix = state.local.matrix().as_dmat4();
    Ok(points
        .transforms()
        .as_chunks::<10>()
        .0
        .iter()
        .zip(visible)
        .map(move |(row, &show)| {
            let [x, y, z, ..] = *row;
            let world = matrix.transform_point3([x.into(), y.into(), z.into()].into());
            (show && state.visible && state.opacity != 0 && world.is_finite())
                .then(|| world.to_array())
        }))
}

pub(super) fn dispatch<const N: usize>(
    gpu: &Gpu,
    pipeline: &std::sync::OnceLock<ComputePipeline>,
    label: &'static str,
    shader: &'static str,
    header: &[u32],
    encoded: impl ExactSizeIterator<Item = [u32; N]>,
    storage_limit: impl Into<Failure> + Copy,
) -> Result<Vec<u32>, Failure> {
    let rows = u32::try_from(encoded.len()).map_err(|_| storage_limit.into())?;
    if rows == 0 {
        return Ok(vec![]);
    }
    let device = gpu.handles().device();
    let limits = device.limits();
    let groups = rows.div_ceil(64);
    let offset = std::mem::size_of_val(header);
    let stride = N * 4;
    let size = offset as u64 + u64::from(rows) * stride as u64;
    let bytes = u64::from(rows.div_ceil(32)) * 4;
    if groups > limits.max_compute_workgroups_per_dimension
        || size > limits.max_storage_buffer_binding_size
        || size > limits.max_buffer_size
    {
        return Err(storage_limit.into());
    }
    let input = buffer(gpu, label, size, BufferUsages::STORAGE, true)?;
    {
        let mut data = input.resource().get_mapped_range_mut(..)?;
        data.slice(..offset)
            .copy_from_slice(bytemuck::cast_slice(header));
        for (row, point) in encoded.enumerate() {
            let start = offset + row * stride;
            data.slice(start..start + stride)
                .copy_from_slice(bytemuck::cast_slice(&point));
        }
    }
    input.resource().unmap();
    let usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
    let output = buffer(gpu, label, bytes, usage, false)?;
    let mapped = staging(gpu, bytes)?;
    let pipeline = pipeline.get_or_init(|| {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some(label),
            source: ShaderSource::Wgsl(shader.into()),
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let entries = [0, 1].map(|binding| BindGroupEntry {
        binding,
        resource: [&input, &output][binding as usize]
            .resource()
            .as_entire_binding(),
    });
    let group = device.create_bind_group(&BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.clear_buffer(output.resource(), 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(output.resource(), 0, mapped.resource(), 0, bytes);
    read(gpu, encoder, mapped, (input, output))
}
