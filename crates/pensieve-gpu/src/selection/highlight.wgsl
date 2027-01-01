@group(0) @binding(0) var<storage,read> bits: array<u32>;
@group(0) @binding(1) var<storage,read> positions: array<vec4f>;

struct Marker {
    @builtin(position) pos: vec4f,
    @location(0) offset: vec2f,
    @location(1) color: vec3f,
    @location(2) opacity: f32,
}

@vertex fn marker(@builtin(vertex_index) i: u32, @builtin(instance_index) row: u32) -> Marker {
    let corners = array(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1),vec2f(-1,1));
    let corner = corners[i % 6u];
    let highlight = i >= 6u;
    let selected = (bits[row / 32u] & (1u << (row % 32u))) != 0u;
    let center = positions[row + 1u].xy;
    var pos = vec2f(-2);
    if all(abs(center) <= vec2f(1)) && (!highlight || selected) {
        pos = center + positions[0].xy * corner * select(2., 3., highlight);
    }
    return Marker(vec4f(pos,0,1), corner, select(vec3f(0.42,0.52,0.62),vec3f(1,0.66,0.06),highlight), positions[0].z);
}

@fragment fn shade(point: Marker) -> @location(0) vec4f {
    if dot(point.offset,point.offset) > 1. { discard; }
    return vec4f(point.color, point.opacity);
}
