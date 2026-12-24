@group(0) @binding(0) var<storage, read> result: u32;

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    return vec4f(p[i], 0, 1);
}

@fragment fn fragment() -> @location(0) vec4f {
    return vec4f(0.1, f32(result) / 255.0, 0.7, 1.0);
}
