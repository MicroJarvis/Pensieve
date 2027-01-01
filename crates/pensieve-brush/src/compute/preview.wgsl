@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    return vec4f(p[i], 0, 1);
}

// egui samples gamma values and blends premultiplied channels on a UNORM target.
fn finish(rgb: vec3f, alpha: f32) -> vec4f {
    return vec4f(clamp(rgb, vec3f(0), vec3f(alpha)), alpha);
}

@group(0) @binding(0) var<storage, read> result: u32;

// Linear straight-alpha chart. Only linear sources need this transfer function.
@fragment fn chart(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let swatches = array(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1),
        vec3f(0), vec3f(1), vec3f(0.18), vec3f(0.003,0.0031308,0.004),
        vec3f(0.75, f32(result)/255.0, 0.125));
    let linear = swatches[(u32(pos.x)+7u)%8u];
    let gamma = select(1.055*pow(linear,vec3f(1.0/2.4))-0.055,
                       linear*12.92, linear<=vec3f(0.0031308));
    let a = array(1.0,0.75,0.5,0.25,0.0)[u32(pos.y)%5u];
    return finish(gamma*a,a);
}

// Four visible SH0 splats of synthetic-97. Brush's projection kernel writes
// nine scalars per splat. The centered camera looks along world +Z.
@group(0) @binding(1) var<storage, read> projected: array<f32>;
@group(0) @binding(2) var<storage, read> transforms: array<f32>;

@fragment fn splats(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    var order = array(0u,1u,2u,3u);
    for (var i=1u; i<4u; i++) {
        var j=i;
        while (j>0u && transforms[10u*order[j-1u]+2u] > transforms[10u*i+2u]) {
            order[j]=order[j-1u];
            j--;
        }
        order[j]=i;
    }
    var rgb=vec3f(0);
    var t=1.0;
    for (var i=0u; i<4u; i++) {
        let b=9u*order[i];
        let d=pos.xy-vec2f(projected[b],projected[b+1u]);
        let sigma=0.5*(d.x*d.x*projected[b+2u]+d.y*d.y*projected[b+4u])
                    +d.x*d.y*projected[b+3u];
        let a=min(0.999,projected[b+5u]*exp(-sigma));
        if (sigma<0.0 || a<1.0/255.0) { continue; }
        let next=t*(1.0-a);
        if (next<=0.0001) { break; }
        let color=vec3f(projected[b+6u],projected[b+7u],projected[b+8u]);
        rgb+=max(color,vec3f(0))*(a*t);
        t=next;
    }
    return finish(rgb,1.0-t);
}

// Brush Packed writes little-endian RGBA8, already composited on black.
override preview_width: u32 = 1u;
override preview_height: u32 = 1u;
@group(0) @binding(3) var<storage, read> pixels: array<u32>;
@fragment fn live(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let x = min(u32(p.x), max(preview_width, 1u) - 1u);
    let y = min(u32(p.y), max(preview_height, 1u) - 1u);
    return vec4f(unpack4x8unorm(pixels[y*preview_width + x]).rgb, 1);
}
