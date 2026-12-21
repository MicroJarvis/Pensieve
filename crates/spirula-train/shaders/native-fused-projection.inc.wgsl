@group(0) @binding(3) var<storage, read> projection_camera: array<u32>;
@group(0) @binding(4) var<storage, read> screen_cotangent: array<u32>;

fn projection_word(i: u32) -> u32 { return projection_camera[i]; }
fn screen(i: u32) -> f32 { return bitcast<f32>(screen_cotangent[i]); }
fn model_f(i: u32) -> f32 { return bitcast<f32>(input[i]); }

@compute @workgroup_size(64)
fn native_update_fused_projection(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= word(0u) { return; }
    dim = word(2u);
    let row = ModelRow(vec3<f32>(model_f(model_word(id, 0u, dim)), model_f(model_word(id, 1u, dim)), model_f(model_word(id, 2u, dim))),
        vec4<f32>(model_f(model_word(id, 3u, dim)), model_f(model_word(id, 4u, dim)), model_f(model_word(id, 5u, dim)), model_f(model_word(id, 6u, dim))),
        vec3<f32>(model_f(model_word(id, 7u, dim)), model_f(model_word(id, 8u, dim)), model_f(model_word(id, 9u, dim))), model_f(model_word(id, 10u, dim)),
        vec3<f32>(model_f(model_word(id, 11u, dim)), model_f(model_word(id, 12u, dim)), model_f(model_word(id, 13u, dim))));
    let i = id * 16u;
    let cotangent = Adjoint(vec3<f32>(screen(i), screen(i+1u), screen(i+2u)), screen(i+3u),
        vec2<f32>(screen(i+4u), screen(i+5u)), vec3<f32>(screen(i+6u), screen(i+7u), screen(i+8u)), screen(i+9u));
    let g = evaluate_projection_gradient(row, cotangent);
    if !g.valid || !finite(g.mean.x) || !finite(g.mean.y) || !finite(g.mean.z) {
        output[window_publication_row(id) + 1u] = 0x7fc00000u;
        return;
    }
    for (var j=0u; j<3u; j++) {
        r[dim+j] = g.mean[j];
        r[dim+7u+j] = g.scale[j];
        r[dim+11u+j] = g.dc[j];
    }
    for (var j=0u; j<4u; j++) { r[dim+3u+j] = g.quat[j]; }
    r[dim+10u] = g.logit;
    native_update_row(id, false, 0u, true);
}
