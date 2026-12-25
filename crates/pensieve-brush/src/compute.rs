use super::BrushBackend;
use brush_cube::{CubeDevice, MainDevice, create_tensor_from_slice};
use cubecl::{
    prelude::*,
    wgpu::{AutoCompiler, RuntimeOptions, WgpuServer, WgpuSetup, try_init_device},
};
use pensieve_engine::Engine;
use pensieve_gpu::{Allocation, Gpu};
pub(crate) mod preview;
pub use preview::Preview;

/// Constructible only here. The resource borrow pins the exact slice returned
/// for this tensor, and the charge and GPU cannot be replaced by the consumer.
pub(crate) struct Scalar<'a> {
    gpu: &'a Gpu,
    tensor: &'a brush_cube::CubeTensor,
    resource: &'a cubecl::wgpu::WgpuResource,
    charge: &'a Allocation,
}

impl Scalar<'_> {
    pub(crate) fn check(&self) -> Result<(), Error> {
        let result = self.tensor.client.read_one(self.tensor.handle.clone())?;
        if result.as_ref() != 121u32.to_ne_bytes() {
            return Err("GPU square mismatch".into());
        }
        self.gpu.handles().wait(None)?;
        Ok(())
    }
}

type Error = Box<dyn std::error::Error + Send + Sync>;

/// Import the exact eframe setup once. Exercise only the training-side
/// arithmetic path, never an optimizer, dataset, or model.
pub fn attach(gpu: Gpu) -> Result<(Engine, Preview), Error> {
    attach_observed(std::rc::Rc::new(gpu), |_, _, _, _| {})
}

pub(crate) fn attach_observed(
    gpu: std::rc::Rc<Gpu>,
    mut observe: impl FnMut(&str, &cubecl::client::Client, u64, Option<&Preview>),
) -> Result<(Engine, Preview), Error> {
    #[cfg(feature = "internal-training")]
    if gpu.handles().adapter().get_info().backend != cubecl::wgpu::wgpu::Backend::Metal {
        return Err("internal-training requires Metal".into());
    }
    let (device, preview) = with_scalar(&gpu, |scalar| {
        let client = &scalar.tensor.client;
        observe("scalar", client, scalar.resource.size, None);
        let preview = scalar.render()?;
        observe("preview", client, scalar.resource.size, Some(&preview));
        Ok(preview)
    })?;
    observe("retired_scalar", &device.client(), 0, Some(&preview));
    Ok((
        Engine::new(BrushBackend {
            device: Some(device),
            #[cfg(feature = "internal-training")]
            resident: None,
            #[cfg(feature = "internal-training")]
            output: Some(super::training::Output::new(gpu, preview.latest.clone())),
        }),
        preview,
    ))
}

/// Only the result may escape this scope, never a reference to the lease.
pub(crate) fn with_scalar<T>(
    gpu: &Gpu,
    consume: impl FnOnce(&Scalar<'_>) -> Result<T, Error>,
) -> Result<(CubeDevice, T), Error> {
    let owner = gpu.handles();
    let setup = WgpuSetup {
        instance: owner.instance().clone(),
        adapter: owner.adapter().clone(),
        device: owner.device().clone(),
        queue: owner.queue().clone(),
        backend: owner.adapter().get_info().backend,
    };
    let burn: MainDevice = try_init_device(setup, RuntimeOptions::try_default()?)?;
    owner.record("import Burn/CubeCL");

    let device = CubeDevice::from(burn);
    let client = device.client();
    if client.service_id().device != cubecl::RuntimeId::strip(device.to_id()) {
        return Err("CubeCL device mismatch".into());
    }
    eprintln!("device={device:?} service={:?}", client.service_id());

    owner.record("compute begin");
    // Brush re-exports Burn's CubeTensor but not its DType. Use Burn's
    // serialized tag to preserve the sole, branch-pinned transitive Burn.
    let dtype = serde_json::from_str(r#""U32""#)?;
    let values = [11u32];
    // Charge the logical slice before entering CubeCL. Its backing pages can
    // outlive the slice and are reported separately by the pool.
    let allocation;
    let pending = gpu.ledger().reserve(size_of_val(&values) as u64)?;
    let tensor = create_tensor_from_slice(&values, &device, dtype);
    allocation = pending.commit();
    if tensor.client.service_id() != client.service_id() || tensor.device != device {
        return Err("Burn tensor on unexpected service".into());
    }
    let lease = client.get_resource::<WgpuServer<AutoCompiler>>(tensor.handle.clone())?;
    let scalar = Scalar {
        gpu,
        tensor: &tensor,
        resource: lease.resource(),
        charge: &allocation,
    };
    square::launch(
        &client,
        CubeCount::new_1d(1),
        CubeDim::new_1d(1),
        tensor.clone().into_tensor_arg(),
    );
    // A four-byte diagnostic read waits for the actual kernel. Rendering
    // consumes the GPU allocation directly, never the returned host bytes.
    scalar.check()?;
    owner.record("compute complete 11^2=121 readback=4");
    let result = consume(&scalar)?;
    Ok((device, result))
}

#[cube(launch)]
fn square(value: &mut Tensor<u32>) {
    value[0] = value[0] * value[0];
}
