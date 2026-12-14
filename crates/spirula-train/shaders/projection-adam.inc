// Camera occupies binding 4 in place of the split pose buffer.
@group(0) @binding(6) var<storage, read> raster: array<u32>;
@group(0) @binding(7) var<storage, read> slots: array<u32>;
var<private> pose: array<f32, 16>;
fn camera_word(i:u32) -> u32 { return projection_gradients[i]; }
fn f(i:u32) -> f32 { return bitcast<f32>(projection_gradients[i]); }
fn m(i:u32) -> f32 { return bitcast<f32>(input[i]); }
fn model_stride() -> u32 { return 48u; }
fn put(i:u32, value:f32) { pose[i % 16u] = value; }
fn projected_value(i:u32) -> f32 { return pose[i % 16u]; }
fn invalidate(out:u32) { pose[15] = 1.0; }
fn apply_pose(row:u32) {
    dim = word(2u);
    let id = word(31u) + row;
    for (var j = 0u; j < 11u; j++) {
        r[dim+j] = pose[select(j+1u,j,j<3u)];
    }
    let valid = merge_color_direction(row*(dim-5u),pose[15] == 0.0);
    finish_geometry(id,row,true,valid);
}
@compute @workgroup_size(64)
fn native_projection_adam(@builtin(global_invocation_id) gid:vec3<u32>) {
    if gid.x >= word(7u) { return; }
    let id = word(31u) + gid.x;
    parameter_raster_row(id,id);
    apply_pose(gid.x);
}
@compute @workgroup_size(64)
fn native_projection_compact_adam(@builtin(global_invocation_id) gid:vec3<u32>) {
    if gid.x >= word(7u) { return; }
    let id = word(31u) + gid.x;
    let rank = slots[id];
    if rank != 0xffffffffu {
        parameter_raster_row(id,rank + slots[word(0u) + id/64u]);
    }
    apply_pose(gid.x);
}
