override width: f32;
override height: f32;

@group(0) @binding(0) var<storage,read> positions: array<vec4f>;

struct Marker {
    @builtin(position) pos: vec4f,
    @location(0) offset: vec2f,
    @location(1) opacity: f32,
    @location(2) color: vec3f,
}

@vertex fn marker(@builtin(vertex_index) i: u32, @builtin(instance_index) row: u32) -> Marker {
    let corners = array(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1),vec2f(-1,1));
    let corner = corners[i];
    let center = positions[row].xy;
    let opacity = positions[row].z;
    let selected = positions[row].w > 0.5;
    var pos = vec2f(-2);
    if all(abs(center) <= vec2f(1)) && opacity > 0.0 {
        let radius = select(2.0, 2.75, selected);
        pos = center + vec2f(radius / width, radius / height) * corner;
    }
    return Marker(
        vec4f(pos,0,1),
        corner,
        opacity,
        select(vec3f(0.42, 0.52, 0.62), vec3f(1.0, 0.66, 0.06), selected),
    );
}

@fragment fn shade(point: Marker) -> @location(0) vec4f {
    if dot(point.offset,point.offset) > 1. { discard; }
    return vec4f(point.color, point.opacity);
}
