// Brush project_visible packs xy, conic, opacity and RGB in nine floats.
// Orthographic centers and conics are produced with a parallel-ray,
// constant screen-space Jacobian before this pass. The raster footprint is
// therefore independent of camera-space Z.
@group(0) @binding(0) var<storage,read> splats: array<f32>;
override width: f32;
override height: f32;

struct Vertex {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) center: vec2f,
    @location(1) @interpolate(flat) conic: vec3f,
    @location(2) @interpolate(flat) rgba: vec4f,
}

@vertex fn footprint(@builtin(vertex_index) i:u32,@builtin(instance_index) index:u32)->Vertex {
    let b=9u*index;
    let center=vec2f(splats[b],splats[b+1u]);
    let q=vec3f(splats[b+2u],splats[b+3u],splats[b+4u]);
    let rgba=vec4f(splats[b+6u],splats[b+7u],splats[b+8u],splats[b+5u]);
    let corners=array(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1),vec2f(-1,1));
    // Axis-aligned support of d^T Q d <= 2 ln(255 alpha).
    let det=q.x*q.z-q.y*q.y;
    var p=vec2f(-2.);
    if det>0. && rgba.a>=1./255. {
        let half_size=ceil(sqrt(2.*log(255.*rgba.a)*q.zx/det))+1.;
        let pixel=center+corners[i]*half_size;
        p=pixel*vec2f(2./width,-2./height)+vec2f(-1,1);
    }
    return Vertex(vec4f(p,0,1),center,q,rgba);
}

@fragment fn blend(v:Vertex)->@location(0) vec4f {
    let d=v.pos.xy-v.center;
    let sigma=0.5*dot(d*d,v.conic.xz)+d.x*d.y*v.conic.y;
    let a=min(0.999,v.rgba.a*exp(-sigma));
    if sigma<0. || a<1./255. { discard; }
    return vec4f(clamp(v.rgba.rgb,vec3f(0),vec3f(1))*a,a);
}
