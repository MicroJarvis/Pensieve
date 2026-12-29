// Each output rank belongs to one (instance, stable point), regardless of
// the order of projection dispatches. No per-instance image or blend.
@group(0) @binding(0) var<storage,read> local: array<f32>;
@group(0) @binding(1) var<storage,read> ranks: array<u32>;
@group(0) @binding(2) var<storage,read_write> ordered: array<f32>;

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let i = id.y * groups.x * 64u + id.x;
    if i >= arrayLength(&ranks) - 1u { return; }
    let scale = unpack4x8unorm(ranks[0]);
    let src = 9u * i;
    let dst = 9u * ranks[i + 1u];
    for (var j = 0u; j < 5u; j++) {
        ordered[dst+j] = local[src+j];
    }
    ordered[dst+5u] = local[src+5u] * scale.a;
    for (var j = 0u; j < 3u; j++) {
        ordered[dst+6u+j] = local[src+6u+j] * scale[j];
    }
}
