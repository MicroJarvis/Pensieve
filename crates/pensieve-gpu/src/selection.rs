//! Immutable GPU values. A combine always writes a fresh, unpublished buffer.
//! Only the editor owns the mapping from an instance's stable IDs to these bits.
use crate::{Gpu, Managed};
use std::sync::Arc;
use wgpu::*;

mod highlight;
pub use highlight::{Layer, render};

type Failure = Box<dyn std::error::Error + Send + Sync>;
type Storage = Arc<Managed<Buffer>>;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Operation {
    #[default]
    Replace = 0,
    Union = 1,
    Intersect = 2,
    Subtract = 3,
    Clear = 4,
    Toggle = 5,
}

#[derive(Clone)]
pub struct Bitmap {
    rows: u32,
    bits: Option<Storage>,
    count: u32,
}

pub(crate) fn buffer(
    gpu: &Gpu,
    name: &str,
    size: u64,
    usage: BufferUsages,
    upload: bool,
) -> Result<Storage, Failure> {
    Ok(Arc::new(gpu.create_buffer_kind(
        crate::AllocationKind::Editing,
        &BufferDescriptor {
            label: Some(name),
            size,
            usage,
            mapped_at_creation: upload,
        },
    )?))
}

pub(crate) fn staging(gpu: &Gpu, size: u64) -> Result<Storage, Failure> {
    buffer(
        gpu,
        "selection readback",
        size,
        BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        false,
    )
}

pub(crate) fn read(
    gpu: &Gpu,
    encoder: CommandEncoder,
    mapped: Storage,
    hold: impl Send + 'static,
) -> Result<Vec<u32>, Failure> {
    let handles = gpu.handles();
    let keep = mapped.clone();
    let submission = handles.submit_tracked(vec![encoder.finish()], move || drop((keep, hold)));
    let (tx, rx) = std::sync::mpsc::channel();
    let raw = mapped.resource();
    raw.map_async(MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    handles.wait(Some(submission))?;
    rx.try_recv()??;
    let result = bytemuck::cast_slice(&raw.get_mapped_range(..)?).to_vec();
    raw.unmap();
    Ok(result)
}

fn tail_mask(rows: u32) -> u32 {
    u32::MAX >> (rows.wrapping_neg() % 32)
}

impl Bitmap {
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Unbound word arithmetic. Inputs are immutable even on allocation or
    /// submission failure. Only the four-byte population count returns to host.
    pub fn combine(
        gpu: &Gpu,
        rows: u32,
        previous: Option<&Self>,
        op: Operation,
        words: &[u32],
    ) -> Result<Self, Failure> {
        let n = rows.div_ceil(32);
        let groups = n.div_ceil(64);
        let bytes = u64::from(n) * 4;
        let device = gpu.handles().device();
        let limits = device.limits();
        if previous.is_some_and(|p| p.rows != rows)
            || words.len() != n as usize
            || bytes + 8 > limits.max_storage_buffer_binding_size
            || groups > limits.max_compute_workgroups_per_dimension
        {
            return Err("invalid selection bitmap size".into());
        }
        if rows == 0 {
            return Ok(Self {
                rows,
                bits: None,
                count: 0,
            });
        }
        let input = buffer(
            gpu,
            "selection operand",
            bytes + 8,
            BufferUsages::STORAGE,
            true,
        )?;
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let bits = buffer(gpu, "selection bits", bytes, usage, false)?;
        let count = buffer(gpu, "selection count", 4, usage, false)?;
        let mapped = staging(gpu, 4)?;
        {
            let mut data = input.resource().get_mapped_range_mut(..)?;
            data.slice(..8)
                .copy_from_slice(bytemuck::cast_slice(&[op as u32, tail_mask(rows)]));
            data.slice(8..).copy_from_slice(bytemuck::cast_slice(words));
        }
        input.resource().unmap();
        let pipeline = gpu.selection.get_or_init(|| {
            let shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("selection"),
                source: ShaderSource::Wgsl(include_str!("selection.wgsl").into()),
            });
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("selection"),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let entries = [0, 1, 2].map(|binding| BindGroupEntry {
            binding,
            resource: [&input, &bits, &count][binding as usize]
                .resource()
                .as_entire_binding(),
        });
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("selection"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let old = previous.and_then(|p| p.bits.clone());
        if let Some(src) = &old {
            encoder.copy_buffer_to_buffer(src.resource(), 0, bits.resource(), 0, bytes);
        } else {
            encoder.clear_buffer(bits.resource(), 0, None);
        }
        encoder.clear_buffer(count.resource(), 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(count.resource(), 0, mapped.resource(), 0, 4);
        let count = read(gpu, encoder, mapped, (old, input, bits.clone(), count))?[0];
        Ok(Self {
            rows,
            bits: Some(bits),
            count,
        })
    }

    /// Explicit diagnostics. Rendering binds the storage buffer directly.
    pub fn read_words(&self, gpu: &Gpu) -> Result<Vec<u32>, Failure> {
        let Some(bits) = &self.bits else {
            return Ok(Vec::new());
        };
        let size = bits.resource().size();
        let mapped = staging(gpu, size)?;
        let mut encoder = gpu
            .handles()
            .device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(bits.resource(), 0, mapped.resource(), 0, size);
        read(gpu, encoder, mapped, bits.clone())
    }
}

#[test]
fn full_and_partial_last_words() {
    for rows in 1..=131 {
        assert_eq!(tail_mask(rows).count_ones(), (rows - 1) % 32 + 1);
    }
}
