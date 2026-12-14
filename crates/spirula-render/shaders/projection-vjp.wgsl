// spirula-shader: projection-vjp version: 1
// Three-buffer ABI v1. Header32 + source/adjoint32*N -> parameter16*N.
struct Params { count: u32, unused0: u32, unused1: u32, unused2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> model: array<u32>;
@group(0) @binding(4) var<storage, read> raster: array<u32>;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
fn camera_word(i:u32) -> u32 { return src[i]; }
fn f(i: u32) -> f32 { return bitcast<f32>(src[i]); }
fn put(i: u32, v: f32) { dst[i] = bitcast<u32>(v); }
fn projected_value(i: u32) -> f32 { return bitcast<f32>(dst[i]); }
fn invalidate(out: u32) { dst[out+15u] = 1u; }
fn model_stride() -> u32 { return p.unused0; }
fn m(index: u32) -> f32 { return bitcast<f32>(model[index]); }

@compute @workgroup_size(64)
fn parameter_vjp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    let at = 32u+32u*i;
    let row = ModelRow(v3(at), vec4<f32>(f(at+4u),f(at+5u),f(at+6u),f(at+7u)),
        v3(at+8u), f(at+11u), v3(at+12u));
    parameter_row(i,row,packed_adjoint(at+16u));
}

@compute @workgroup_size(64)
fn parameter_vjp_resident(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    parameter_row(i,resident_model_row(i),packed_adjoint(32u+10u*i));
}

@compute @workgroup_size(64)
fn parameter_vjp_device_raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    parameter_raster_row(i, i);
}

@compute @workgroup_size(64)
fn parameter_vjp_compact_raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    let rank = slots[i];
    if rank == 0xffffffffu {
        clear_parameter_row(16u*i);
        return;
    }
    parameter_raster_row(i, rank + slots[p.count + i/64u]);
}
