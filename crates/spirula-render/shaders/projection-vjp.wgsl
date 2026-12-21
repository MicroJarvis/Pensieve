// spirula-shader: projection-vjp version: 1
// Three-buffer ABI v1. Header32 + source/adjoint32*N -> parameter16*N.
struct Params { count: u32, unused0: u32, unused1: u32, unused2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> model: array<u32>;
@group(0) @binding(4) var<storage, read> raster: array<u32>;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
fn f(i: u32) -> f32 { return bitcast<f32>(src[i]); }
fn v3(i: u32) -> vec3<f32> { return vec3<f32>(f(i), f(i+1u), f(i+2u)); }
fn put(i: u32, v: f32) { dst[i] = bitcast<u32>(v); }
fn finite(v: f32) -> bool { return abs(v) <= 3.402823466e38; }
fn m(index: u32) -> f32 { return bitcast<f32>(model[index]); }
fn model_vec(index: u32) -> vec3<f32> { return vec3<f32>(m(index), m(index+1u), m(index+2u)); }
fn packed_adjoint(at: u32) -> Adjoint {
    return Adjoint(v3(at), f(at+3u), vec2<f32>(f(at+4u),f(at+5u)), v3(at+6u), f(at+9u));
}

fn resident_model_row(i: u32) -> ModelRow {
    let at = i*p.unused0;
    return ModelRow(model_vec(at),vec4<f32>(m(at+3u),m(at+4u),m(at+5u),m(at+6u)),
        model_vec(at+7u),m(at+10u),model_vec(at+11u));
}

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

fn raster_f(index: u32) -> f32 { return bitcast<f32>(raster[index]); }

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

fn parameter_raster_row(i: u32, slot: u32) {
    let at = 16u*slot;
    let upstream = Adjoint(
        vec3<f32>(raster_f(at),raster_f(at+1u),raster_f(at+2u)),
        raster_f(at+3u),
        vec2<f32>(raster_f(at+4u),raster_f(at+5u)),
        vec3<f32>(raster_f(at+6u),raster_f(at+7u),raster_f(at+8u)),
        raster_f(at+9u));
    parameter_row(i,resident_model_row(i),upstream);
}

fn clear_parameter_row(out: u32) {
    for (var j=0u; j<16u; j++) { dst[out+j] = 0u; }
}

fn projection_word(i: u32) -> u32 { return src[i]; }
fn parameter_row(i: u32, row: ModelRow, upstream: Adjoint) {
    let out = 16u*i;
    clear_parameter_row(out);
    let g = evaluate_projection_gradient(row, upstream);
    for (var axis=0u; axis<3u; axis++) {
        put(out+axis,g.mean[axis]); put(out+8u+axis,g.scale[axis]); put(out+12u+axis,g.dc[axis]);
    }
    for (var axis=0u; axis<4u; axis++) { put(out+4u+axis,g.quat[axis]); }
    put(out+11u,g.logit);
    dst[out+15u] = u32(!g.valid);
}
