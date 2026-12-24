//! Shared GPU device, budgets and resource management.

// The workspace shader IR must be accepted by the patched wgpu API.
const _: fn(naga::Module) -> wgpu::ShaderSource<'static> =
    |module| wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module));
