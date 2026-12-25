// Brush Packed is little-endian RGBA8. Composite on black in the viewport.
@group(0) @binding(0) var<storage, read> pixels: array<u32>;

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    return vec4f(p[i], 0, 1);
}

@fragment fn display(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return vec4f(unpack4x8unorm(pixels[u32(p.y)*1920u + u32(p.x)]).rgb, 1);
}
