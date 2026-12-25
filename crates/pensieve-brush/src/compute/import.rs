use brush_cube::{CubeDevice, MainDevice};
use cubecl::wgpu::{RuntimeOptions, WgpuSetup, try_init_device};
pub(crate) fn existing(
    owner: &pensieve_gpu::Handles,
) -> Result<CubeDevice, Box<dyn std::error::Error + Send + Sync>> {
    // The registered GPU now also serves the scene manager by reference.
    // Enforce the unique Existing import across both public attachment paths.
    static IMPORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    IMPORTED.set(()).map_err(|_| "CubeCL already attached")?;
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

    Ok(device)
}
