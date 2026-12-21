fn identity() -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(1.0,0.0,0.0), vec3<f32>(0.0,1.0,0.0), vec3<f32>(0.0,0.0,1.0));
}
fn skew(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(0.0,v.z,-v.y), vec3<f32>(-v.z,0.0,v.x), vec3<f32>(v.y,-v.x,0.0));
}
fn outer(a: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> { return mat3x3<f32>(a*b.x,a*b.y,a*b.z); }
fn frobenius(a: mat3x3<f32>, b: mat3x3<f32>) -> f32 { return dot(a[0],b[0])+dot(a[1],b[1])+dot(a[2],b[2]); }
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

struct ProjectionGradient {
    mean: vec3<f32>,
    quat: vec4<f32>,
    scale: vec3<f32>,
    logit: f32,
    dc: vec3<f32>,
    valid: bool,
}
fn zero_projection_gradient(valid: bool) -> ProjectionGradient {
    return ProjectionGradient(vec3<f32>(0.0), vec4<f32>(0.0), vec3<f32>(0.0), 0.0, vec3<f32>(0.0), valid);
}
fn projection_f(i: u32) -> f32 { return bitcast<f32>(projection_word(i)); }
fn projection_v3(i: u32) -> vec3<f32> {
    return vec3<f32>(projection_f(i), projection_f(i + 1u), projection_f(i + 2u));
}
fn projection_finite(v: f32) -> bool { return abs(v) <= 3.402823466e38; }
fn evaluate_projection_gradient(row: ModelRow, upstream: Adjoint) -> ProjectionGradient {
    let color_g = upstream.color;
    let opacity_g = upstream.opacity;
    let pixel_g = upstream.pixel;
    let cov_g = upstream.covariance;
    let ray_g = upstream.ray_depth;
    if all(color_g==vec3<f32>(0.0)) && opacity_g==0.0 && all(pixel_g==vec2<f32>(0.0))
        && all(cov_g==vec3<f32>(0.0)) && ray_g==0.0 { return zero_projection_gradient(true); }
    let view = mat3x3<f32>(vec3<f32>(projection_f(8u),projection_f(11u),projection_f(14u)), vec3<f32>(projection_f(9u),projection_f(12u),projection_f(15u)), vec3<f32>(projection_f(10u),projection_f(13u),projection_f(16u)));
    let c = view*(row.mean-projection_v3(20u));
    let d = -c.z;
    let ray = length(c);
    if !projection_finite(d) || d<=0.0 || !projection_finite(ray) || ray<=0.0 { return zero_projection_gradient(false); }
    let raw_q = row.rotation;
    let qnorm = length(raw_q);
    if !projection_finite(qnorm) || qnorm<=0.0 { return zero_projection_gradient(false); }
    let q = raw_q/qnorm;
    let qw=q.x; let x=q.y; let y=q.z; let z=q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0-2.0*(y*y+z*z),2.0*(x*y+qw*z),2.0*(x*z-qw*y)),
        vec3<f32>(2.0*(x*y-qw*z),1.0-2.0*(x*x+z*z),2.0*(y*z+qw*x)),
        vec3<f32>(2.0*(x*z+qw*y),2.0*(y*z-qw*x),1.0-2.0*(x*x+y*y)));
    let fx=projection_f(4u); let fy=projection_f(5u); let cx=projection_f(6u); let cy=projection_f(7u);
    let u=fx*c.x/d; let v=-fy*c.y/d;
    let xlo=-0.15*f32(projection_word(0u))-cx; let xhi=1.15*f32(projection_word(0u))-cx;
    let ylo=-0.15*f32(projection_word(1u))-cy; let yhi=1.15*f32(projection_word(1u))-cy;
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
    var result = ProjectionGradient(mean_g, quat_g, scale_g, logit_g, dc_g, projection_finite(logit_g));
    for (var j = 0u; j < 3u; j++) {
        result.valid = result.valid && projection_finite(mean_g[j]) && projection_finite(scale_g[j]) && projection_finite(dc_g[j]);
    }
    for (var j = 0u; j < 4u; j++) { result.valid = result.valid && projection_finite(quat_g[j]); }
    return result;
}
