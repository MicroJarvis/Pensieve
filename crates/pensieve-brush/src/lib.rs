//! Brush backend adapter. Only this crate may depend on upstream Brush.

// Check the actual Burn re-exports and renderer types even in a headless check.
// Keep all upstream types private to the adapter.
const _: fn(brush_cube::MainDevice) -> cubecl::wgpu::WgpuDevice = std::convert::identity;
const _: fn(brush_cube::CubeDevice) -> cubek::cubecl::Device = std::convert::identity;
const _: fn(brush_render::camera::Camera) -> glam::Vec3 = |camera| camera.position;
