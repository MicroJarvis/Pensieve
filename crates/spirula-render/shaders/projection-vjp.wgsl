// spirula-shader: projection-vjp version: 1
// Three-buffer ABI v1. Header32 + source/adjoint32*N -> parameter16*N.
struct Params { count: u32, unused0: u32, unused1: u32, unused2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> model: array<u32>;
@group(0) @binding(4) var<storage, read> raster: array<u32>;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
fn f(i: u32) -> f32 { return bitcast<f32>(src[i]); }
fn v3(i: u32) -> vec3<f32> { return vec3<f32>(f(i), f(i+1u), f(i+2u)); }
fn put(i: u32, v: f32) { dst[i] = bitcast<u32>(v); }
fn finite(v: f32) -> bool { return abs(v) <= 3.402823466e38; }
fn identity() -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(1.0,0.0,0.0), vec3<f32>(0.0,1.0,0.0), vec3<f32>(0.0,0.0,1.0));
}
fn skew(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(0.0,v.z,-v.y), vec3<f32>(-v.z,0.0,v.x), vec3<f32>(v.y,-v.x,0.0));
}
fn outer(a: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> { return mat3x3<f32>(a*b.x,a*b.y,a*b.z); }
fn frobenius(a: mat3x3<f32>, b: mat3x3<f32>) -> f32 { return dot(a[0],b[0])+dot(a[1],b[1])+dot(a[2],b[2]); }
fn m(index: u32) -> f32 { return bitcast<f32>(model[index]); }
fn model_vec(index: u32) -> vec3<f32> { return vec3<f32>(m(index), m(index+1u), m(index+2u)); }
struct ModelRow {
    mean: vec3<f32>,
    rotation: vec4<f32>,
    scales: vec3<f32>,
    logit: f32,
    dc: vec3<f32>,
}

struct Adjoint {
    color: vec3<f32>,
    opacity: f32,
    pixel: vec2<f32>,
    covariance: vec3<f32>,
    ray_depth: f32,
}

fn packed_adjoint(at: u32) -> Adjoint {
    return Adjoint(v3(at), f(at+3u), vec2<f32>(f(at+4u),f(at+5u)), v3(at+6u), f(at+9u));
}

fn resident_model_row(i: u32) -> ModelRow {
    let at = i*p.unused0;
    return ModelRow(model_vec(at),vec4<f32>(m(at+3u),m(at+4u),m(at+5u),m(at+6u)),
        model_vec(at+7u),m(at+10u),model_vec(at+11u));
}

@compute @workgroup_size(64)
fn parameter_vjp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    let at = 32u+32u*i;
    let row = ModelRow(v3(at), vec4<f32>(f(at+4u),f(at+5u),f(at+6u),f(at+7u)),
        v3(at+8u), f(at+11u), v3(at+12u));
    parameter_row(i,row,packed_adjoint(at+16u));
}

@compute @workgroup_size(64)
fn parameter_vjp_resident(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    parameter_row(i,resident_model_row(i),packed_adjoint(32u+10u*i));
}

fn raster_f(index: u32) -> f32 { return bitcast<f32>(raster[index]); }

@compute @workgroup_size(64)
fn parameter_vjp_device_raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    parameter_raster_row(i, i);
}

@compute @workgroup_size(64)
fn parameter_vjp_compact_raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    let rank = slots[i];
    if rank == 0xffffffffu {
        clear_parameter_row(16u*i);
        return;
    }
    parameter_raster_row(i, rank + slots[p.count + i/64u]);
}

fn parameter_raster_row(i: u32, slot: u32) {
    let at = 16u*slot;
    let upstream = Adjoint(
        vec3<f32>(raster_f(at),raster_f(at+1u),raster_f(at+2u)),
        raster_f(at+3u),
        vec2<f32>(raster_f(at+4u),raster_f(at+5u)),
        vec3<f32>(raster_f(at+6u),raster_f(at+7u),raster_f(at+8u)),
        raster_f(at+9u));
    parameter_row(i,resident_model_row(i),upstream);
}

fn clear_parameter_row(out: u32) {
    for (var j=0u; j<16u; j++) { dst[out+j] = 0u; }
}

fn parameter_row(i: u32, row: ModelRow, upstream: Adjoint) {
    let out = 16u*i;
    clear_parameter_row(out);
    let color_g = upstream.color;
    let opacity_g = upstream.opacity;
    let pixel_g = upstream.pixel;
    let cov_g = upstream.covariance;
    let ray_g = upstream.ray_depth;
    if all(color_g==vec3<f32>(0.0)) && opacity_g==0.0 && all(pixel_g==vec2<f32>(0.0))
        && all(cov_g==vec3<f32>(0.0)) && ray_g==0.0 { return; }
    let view = mat3x3<f32>(vec3<f32>(f(8u),f(11u),f(14u)), vec3<f32>(f(9u),f(12u),f(15u)), vec3<f32>(f(10u),f(13u),f(16u)));
    let c = view*(row.mean-v3(20u));
    let d = -c.z;
    let ray = length(c);
    if !finite(d) || d<=0.0 || !finite(ray) || ray<=0.0 { dst[out+15u]=1u; return; }
    let raw_q = row.rotation;
    let qnorm = length(raw_q);
    if !finite(qnorm) || qnorm<=0.0 { dst[out+15u]=1u; return; }
    let q = raw_q/qnorm;
    let qw=q.x; let x=q.y; let y=q.z; let z=q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0-2.0*(y*y+z*z),2.0*(x*y+qw*z),2.0*(x*z-qw*y)),
        vec3<f32>(2.0*(x*y-qw*z),1.0-2.0*(x*x+z*z),2.0*(y*z+qw*x)),
        vec3<f32>(2.0*(x*z+qw*y),2.0*(y*z-qw*x),1.0-2.0*(x*x+y*y)));
    let fx=f(4u); let fy=f(5u); let cx=f(6u); let cy=f(7u);
    let u=fx*c.x/d; let v=-fy*c.y/d;
    let xlo=-0.15*f32(src[0])-cx; let xhi=1.15*f32(src[0])-cx;
    let ylo=-0.15*f32(src[1])-cy; let yhi=1.15*f32(src[1])-cy;
    let cu=clamp(u,xlo,xhi); let cv=clamp(v,ylo,yhi);
    let mu=select(0.0,1.0,u>xlo && u<xhi); let mv=select(0.0,1.0,v>ylo && v<yhi);
    let jac=mat3x2<f32>(vec2<f32>(fx/d,0.0),vec2<f32>(0.0,-fy/d),vec2<f32>(cu/d,cv/d));
    let scales=exp(row.scales);
    let diag=mat3x3<f32>(vec3<f32>(scales.x,0.0,0.0),vec3<f32>(0.0,scales.y,0.0),vec3<f32>(0.0,0.0,scales.z));
    let axes=view*rotation;
    let k=axes*diag;
    let b=jac*k;
    let gcov=mat2x2<f32>(vec2<f32>(cov_g.x,0.5*cov_g.y),vec2<f32>(0.5*cov_g.y,cov_g.z));
    let gb=(gcov*b)*2.0;
    let gj=gb*transpose(k);
    let gk=transpose(jac)*gb;
    let scale_square_delta=(scales-vec3<f32>(scales.z))*(scales+vec3<f32>(scales.z));
    let rotation_covariance_gradient=transpose(view)*transpose(jac)*(gcov*(jac*axes))*2.0;
    let gr=mat3x3<f32>(
        rotation_covariance_gradient[0]*scale_square_delta.x,
        rotation_covariance_gradient[1]*scale_square_delta.y,
        rotation_covariance_gradient[2]*scale_square_delta.z);
    let scale_g=vec3<f32>(dot(gk[0],axes[0]),dot(gk[1],axes[1]),dot(gk[2],axes[2]))*scales;
    let d2=d*d;
    let gcam=vec3<f32>(
        pixel_g.x*fx/d+gj[2].x*mu*fx/d2,
        -pixel_g.y*fy/d-gj[2].y*mv*fy/d2,
        (pixel_g.x*u+pixel_g.y*v)/d+(gj[0].x*fx-gj[1].y*fy+gj[2].x*(mu*u+cu)+gj[2].y*(mv*v+cv))/d2
    )+ray_g*c/ray;
    let mean_g=transpose(view)*gcam;
    let qv=q.yzw;
    var gq=vec4<f32>(0.0);
    let dw=identity()*(2.0*qw)+skew(qv)*2.0;
    gq.x=frobenius(gr,dw);
    for (var axis=0u; axis<3u; axis++) {
        var e=vec3<f32>(0.0); e[axis]=1.0;
        let factor=-2.0;
        let dr=identity()*(factor*qv[axis])+(outer(e,qv)+outer(qv,e))*2.0+skew(e)*(2.0*qw);
        gq[axis+1u]=frobenius(gr,dr);
    }
    let quat_g=(gq-q*dot(q,gq))/qnorm;
    let logit=row.logit;
    let e=exp(-abs(logit));
    let opacity=select(e/(1.0+e),1.0/(1.0+e),logit>=0.0);
    let logit_g=opacity_g*opacity*(1.0-opacity);
    let dc_raw=row.dc*0.28209479177387814+0.5;
    let dc_g=select(vec3<f32>(0.0),color_g*0.28209479177387814,dc_raw>vec3<f32>(0.0));
    for (var axis=0u; axis<3u; axis++) {
        put(out+axis,mean_g[axis]); put(out+8u+axis,scale_g[axis]); put(out+12u+axis,dc_g[axis]);
    }
    for (var axis=0u; axis<4u; axis++) { put(out+4u+axis,quat_g[axis]); }
    put(out+11u,logit_g);
    for (var word=0u; word<15u; word++) {
        if !finite(bitcast<f32>(dst[out+word])) { dst[out+15u]=1u; }
    }
}
