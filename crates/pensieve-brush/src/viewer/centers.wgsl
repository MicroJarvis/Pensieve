@group(0) @binding(0) var<storage,read> positions: array<vec4f>;

struct Marker {
    @builtin(position) pos: vec4f,
    @location(0) offset: vec2f,
    @location(1) opacity: f32,
}

@vertex fn marker(@builtin(vertex_index) i: u32, @builtin(instance_index) row: u32) -> Marker {
    let corners = array(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1),vec2f(-1,1));
    let corner = corners[i];
    let center = positions[row].xy;
    let opacity = positions[row].z;
    var pos = vec2f(-2);
    if all(abs(center) <= vec2f(1)) && opacity > 0.0 {
        pos = center + vec2f(2.0 / width, 2.0 / height) * corner;
    }
    return Marker(vec4f(pos,0,1), corner, opacity);
}

@fragment fn shade(point: Marker) -> @location(0) vec4f {
    if dot(point.offset,point.offset) > 1. { discard; }
    return vec4f(0.42, 0.52, 0.62, point.opacity);
}
