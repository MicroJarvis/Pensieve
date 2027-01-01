//! Compact, ordered coverage masks for the display. At most 32 bytes per
//! projected point plus tail padding, independent of attachment dimensions.
use super::*;
use crate::{Managed, VIEWPORT_FORMAT};

pub struct ScenePass {
    pipeline: RenderPipeline,
    group: BindGroup,
    _buffers: [Managed<Buffer>; 2],
}

impl ScenePass {
    pub fn prepare(
        gpu: &Gpu,
        encoder: &mut CommandEncoder,
        projection: &Buffer,
        [width, height]: [u32; 2],
    ) -> Result<Self, Failure> {
        let device = gpu.handles().device();
        let count = u32::try_from(projection.size() / 36)?;
        let words = count.div_ceil(32);
        let groups = words.div_ceil(64);
        let bytes = u64::from(words) * 256 * 4;
        if count == 0
            || !projection.size().is_multiple_of(36)
            || groups > device.limits().max_compute_workgroups_per_dimension
            || bytes > device.limits().max_storage_buffer_binding_size
        {
            return Err("invalid scene projection or storage limit".into());
        }
        let tiles = gpu.create_buffer_kind(
            crate::AllocationKind::Editing,
            &BufferDescriptor {
                label: Some("scene coverage"),
                size: bytes,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            },
        )?;
        let region = gpu.create_buffer_kind(
            crate::AllocationKind::Editing,
            &BufferDescriptor {
                label: Some("scene tile extent"),
                size: 24,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )?;
        gpu.handles().queue().write_buffer(
            region.resource(),
            0,
            bytemuck::cast_slice(&[0, 0, width.div_ceil(16), height.div_ceil(16), 0, count]),
        );
        let bind = |layout: BindGroupLayout| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("scene projections"),
                layout: &layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: projection.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: region.resource().as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: tiles.resource().as_entire_binding(),
                    },
                ],
            })
        };
        let bounds = &pipelines(gpu)[0];
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(bounds);
            pass.set_bind_group(0, &bind(bounds.get_bind_group_layout(0)), &[]);
            pass.dispatch_workgroups(groups, 256, 1);
        }
        let pipeline = gpu.scene_pipeline.get_or_init(|| {
            let shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("unified scene"),
                source: ShaderSource::Wgsl(include_str!("../picking.wgsl").into()),
            });
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("unified scene"),
                layout: None,
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some("screen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: Some("scene"),
                    compilation_options: Default::default(),
                    targets: &[Some(VIEWPORT_FORMAT.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        Ok(Self {
            pipeline: pipeline.clone(),
            group: bind(pipeline.get_bind_group_layout(0)),
            _buffers: [tiles, region],
        })
    }

    pub fn draw(&self, pass: &mut RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}
