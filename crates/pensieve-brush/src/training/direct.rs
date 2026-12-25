//! Native final pass for the reviewed four-visible-splat fixture only.
use super::*;
use crate::compute::preview::{binding, encode};
use brush_cube::{CubeCount, CubeDim, create_tensor, create_tensor_from_slice};
use brush_render::{
    camera::calculate_jacobian_clamp_limits,
    kernels::{helpers::PROJECTED_LANES_USIZE, project_visible},
    render::calc_tile_bounds,
    shaders::helpers::ProjectUniforms,
};
use cubecl::wgpu::{AutoCompiler, WgpuServer};

const _: () = assert!(PROJECTED_LANES_USIZE == 9);

pub(super) struct Projection {
    indices: CubeTensor,
    inverse: CubeTensor,
    projected: CubeTensor,
}

pub(super) fn tensors(model: &Splats) -> [CubeTensor; 3] {
    [
        resolve_to_cube_float(model.transforms.val().inner()),
        resolve_to_cube_float(model.sh_coeffs.val().inner()),
        resolve_to_cube_float(model.raw_opacities.val().inner()),
    ]
}

impl Projection {
    pub(super) fn new(device: &CubeDevice) -> Result<Self, EngineError> {
        let uint = serde_json::from_str(r#""U32""#).map_err(|_| EngineError::InvalidOutput)?;
        let float = serde_json::from_str(r#""F32""#).map_err(|_| EngineError::InvalidOutput)?;
        Ok(Self {
            indices: create_tensor_from_slice(&[0u32, 1, 2, 3], device, uint),
            inverse: create_tensor([1], device, uint),
            projected: create_tensor([4, PROJECTED_LANES_USIZE], device, float),
        })
    }

    pub(super) fn encode(
        &self,
        image: &pensieve_viewport::NativeImage,
        gpu: &Gpu,
        params: [CubeTensor; 3],
        device: &CubeDevice,
        size: glam::UVec2,
    ) -> Result<cubecl::wgpu::wgpu::CommandBuffer, Box<dyn std::error::Error + Send + Sync>> {
        let camera = camera();
        let pinhole_params = camera.build_pinhole_params(size);
        let uniforms = ProjectUniforms {
            viewmat: glam::Mat4::from(camera.world_to_local()).to_cols_array_2d(),
            camera_model: camera.camera_model,
            camera_position: [0.; 4],
            half_max_render_fov: 0.5 * 1.05 * std::f32::consts::SQRT_2,
            pinhole_params,
            jacobian_clamp_limits: calculate_jacobian_clamp_limits(
                size,
                pinhole_params,
                camera.camera_model,
            ),
            img_size: size.into(),
            tile_bounds: calc_tile_bounds(size).into(),
            sh_degree: 0,
            total_splats: 4,
            num_visible: 4,
            log_scale_offset: 0.,
        };
        let client = device.client();
        for (t, n) in params.iter().zip([160, 48, 16]) {
            if t.device != *device
                || t.client.service_id() != client.service_id()
                || t.handle.size_in_used() != n
            {
                return Err("unexpected resident parameter binding".into());
            }
        }
        let [transforms, sh, opacity] = params;
        // No min-scale or backward map for this model. The kernel does not
        // access those arguments when their compile-time flags are false.
        project_visible::project_visible_kernel::launch(
            &client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(project_visible::WG_SIZE),
            transforms.clone().into_tensor_arg(),
            sh.into_tensor_arg(),
            opacity.clone().into_tensor_arg(),
            opacity.into_tensor_arg(),
            self.indices.clone().into_tensor_arg(),
            self.inverse.clone().into_tensor_arg(),
            self.projected.clone().into_tensor_arg(),
            uniforms.to_launch_object(),
            false,
            false,
            false,
            0,
            camera.camera_model,
        );
        client.flush()?;
        let projected =
            client.get_resource::<WgpuServer<AutoCompiler>>(self.projected.handle.clone())?;
        let positions =
            client.get_resource::<WgpuServer<AutoCompiler>>(transforms.handle.clone())?;
        let command = encode(
            gpu.handles(),
            image.view(),
            "splats",
            &[
                binding(projected.resource(), 1, 144)?,
                binding(positions.resource(), 2, 160)?,
            ],
        )?;
        // Keep the exact CubeCL allocations pinned even when the producer
        // advances or drops the resident model before the final pass finishes.
        command.on_submitted_work_done(move || drop((projected, positions)));
        Ok(command)
    }
}
