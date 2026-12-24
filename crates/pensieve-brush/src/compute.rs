use super::BrushBackend;
use brush_cube::{CubeDevice, MainDevice, create_tensor_from_slice};
use cubecl::{
    prelude::*,
    wgpu::{AutoCompiler, RuntimeOptions, WgpuServer, WgpuSetup, try_init_device},
};
use pensieve_engine::Engine;
use pensieve_gpu::{Gpu, Handles, Preview};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// Import the exact eframe setup once. Exercise only the training-side
/// arithmetic path, never an optimizer, dataset, or model.
pub fn attach(gpu: Gpu) -> Result<(Engine, Preview), Error> {
    let owner = gpu.handles();
    let setup = WgpuSetup {
        instance: owner.instance.clone(),
        adapter: owner.adapter.clone(),
        device: owner.device.clone(),
        queue: owner.queue.clone(),
        backend: owner.adapter.get_info().backend,
    };
    let imported = Handles {
        instance: setup.instance.clone(),
        adapter: setup.adapter.clone(),
        device: setup.device.clone(),
        queue: setup.queue.clone(),
    };
    owner.verify(&imported)?;
    let burn: MainDevice = try_init_device(setup, RuntimeOptions::try_default()?)?;
    imported.record("import Burn/CubeCL");

    let device = CubeDevice::from(burn);
    let client = device.client();
    if client.service_id().device != cubecl::RuntimeId::strip(device.to_id()) {
        return Err("CubeCL device mismatch".into());
    }
    eprintln!("device={device:?} service={:?}", client.service_id());

    imported.record("compute begin");
    // Brush re-exports Burn's CubeTensor but not its DType. Use Burn's
    // serialized tag to preserve the sole, branch-pinned transitive Burn.
    let tensor = create_tensor_from_slice(&[11u32], &device, serde_json::from_str(r#""U32""#)?);
    if tensor.client.service_id() != client.service_id() || tensor.device != device {
        return Err("Burn tensor on unexpected service".into());
    }
    let lease = client.get_resource::<WgpuServer<AutoCompiler>>(tensor.handle.clone())?;
    let resource = lease.resource();
    let buffer = gpu.register_scalar(&resource.buffer, resource.offset);
    square::launch(
        &client,
        CubeCount::new_1d(1),
        CubeDim::new_1d(1),
        tensor.clone().into_tensor_arg(),
    );
    // A four-byte diagnostic read waits for the actual kernel. Rendering
    // consumes the GPU allocation directly, never the returned host bytes.
    let result = client.read_one(tensor.handle)?;
    if result.as_ref() != 121u32.to_ne_bytes() {
        return Err("GPU square mismatch".into());
    }
    imported.wait(None)?;
    imported.record("compute complete 11^2=121 readback=4");
    let preview = buffer.render()?;
    drop(lease);
    Ok((
        Engine::new(BrushBackend {
            device: Some(device),
        }),
        preview,
    ))
}

#[cube(launch)]
fn square(value: &mut Tensor<u32>) {
    value[0] = value[0] * value[0];
}
