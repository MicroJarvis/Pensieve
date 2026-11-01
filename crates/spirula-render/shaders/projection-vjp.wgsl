// spirula-shader: projection-vjp version: 1
// Three-buffer ABI v1. Header32 + source/adjoint32*N -> parameter16*N.
struct Params { count: u32, unused0: u32, unused1: u32, unused2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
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

@compute @workgroup_size(64)
fn parameter_vjp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count { return; }
    let out = 16u*i;
    for (var j=0u; j<16u; j++) { dst[out+j] = 0u; }
    let at = 32u+32u*i;
    let color_g = v3(at+16u);
    let opacity_g = f(at+19u);
    let pixel_g = vec2<f32>(f(at+20u),f(at+21u));
    let cov_g = v3(at+22u);
    let ray_g = f(at+25u);
    if all(color_g==vec3<f32>(0.0)) && opacity_g==0.0 && all(pixel_g==vec2<f32>(0.0))
        && all(cov_g==vec3<f32>(0.0)) && ray_g==0.0 { return; }
    let view = mat3x3<f32>(vec3<f32>(f(8u),f(11u),f(14u)), vec3<f32>(f(9u),f(12u),f(15u)), vec3<f32>(f(10u),f(13u),f(16u)));
    let c = view*(v3(at)-v3(20u));
    let d = -c.z;
    let ray = length(c);
    if !finite(d) || d<=0.0 || !finite(ray) || ray<=0.0 { dst[out+15u]=1u; return; }
    let raw_q = vec4<f32>(f(at+4u),f(at+5u),f(at+6u),f(at+7u));
    let native_raw = src[3u]!=0u;
    var qnorm = 1.0;
    var q = raw_q;
    if !native_raw {
        qnorm = length(raw_q);
        if !finite(qnorm) || qnorm<=0.0 { dst[out+15u]=1u; return; }
        q = raw_q/qnorm;
    }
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
    let scales=exp(v3(at+8u));
    let diag=mat3x3<f32>(vec3<f32>(scales.x,0.0,0.0),vec3<f32>(0.0,scales.y,0.0),vec3<f32>(0.0,0.0,scales.z));
    let axes=view*rotation;
    let k=axes*diag;
    let b=jac*k;
    let gcov=mat2x2<f32>(vec2<f32>(cov_g.x,0.5*cov_g.y),vec2<f32>(0.5*cov_g.y,cov_g.z));
    let gb=(gcov*b)*2.0;
    let gj=gb*transpose(k);
    let gk=transpose(jac)*gb;
    let gr=transpose(view)*gk*diag;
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
    var dw=identity()*(2.0*qw)+skew(qv)*2.0; if native_raw {dw=skew(qv)*2.0;}
    gq.x=frobenius(gr,dw);
    for (var axis=0u; axis<3u; axis++) {
        var e=vec3<f32>(0.0); e[axis]=1.0;
        let factor=select(-2.0,-4.0,native_raw);
        let dr=identity()*(factor*qv[axis])+(outer(e,qv)+outer(qv,e))*2.0+skew(e)*(2.0*qw);
        gq[axis+1u]=frobenius(gr,dr);
    }
    var quat_g=(gq-q*dot(q,gq))/qnorm; if native_raw {quat_g=gq;}
    let logit=f(at+11u);
    let e=exp(-abs(logit));
    let opacity=select(e/(1.0+e),1.0/(1.0+e),logit>=0.0);
    let logit_g=opacity_g*opacity*(1.0-opacity);
    let dc_raw=v3(at+12u)*0.28209479177387814+0.5;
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
