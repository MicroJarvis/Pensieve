fn v3(i: u32) -> vec3<f32> { return vec3<f32>(f(i), f(i+1u), f(i+2u)); }
fn projection_finite(v: f32) -> bool { return abs(v) <= 3.402823466e38; }
// Avoid subtracting two rounded exponentials for almost isotropic splats.
// exp(2a)-exp(2b) = 2 exp(a+b) sinh(a-b).
fn variance_delta(a:f32,b:f32,sa:f32,sb:f32)->f32 {
    let d=a-b;
    if abs(d)<0.0625 {
        let t=d*d;
        return 2.0*exp(a+b)*d*(1.0+t*(1.0/6.0+t/120.0));
    }
    return (sa-sb)*(sa+sb);
}
// For large scales, absorb the common scale in both projected axes before
// forming the bilinear product. Neither exp(2*max(a,b)) nor the unscaled
// (possibly subnormal) matrix entry is needed. Both shifted logs are <= 0.
fn scaled_torque(a:f32,b:f32,u:vec2<f32>,v:vec2<f32>,g:mat2x2<f32>)->f32 {
    if a==b { return 0.0; }
    let shift=max(a,b);
    let scale=exp(shift);
    let delta=variance_delta(a-shift,b-shift,exp(a-shift),exp(b-shift));
    return dot(u*scale,g*(v*scale))*delta;
}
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
    let at = i*model_stride();
    return ModelRow(model_vec(at),vec4<f32>(m(at+3u),m(at+4u),m(at+5u),m(at+6u)),
        model_vec(at+7u),m(at+10u),model_vec(at+11u));
}

fn raster_f(index: u32) -> f32 { return bitcast<f32>(raster[index]); }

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
    for (var j=0u; j<16u; j++) { put(out+j, 0.0); }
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
    if !projection_finite(d) || d<=0.0 || !projection_finite(ray) || ray<=0.0 { invalidate(out); return; }
    let raw_q = row.rotation;
    let qnorm = length(raw_q);
    if !projection_finite(qnorm) || qnorm<=0.0 { invalidate(out); return; }
    let q = raw_q/qnorm;
    let qw=q.x; let x=q.y; let y=q.z; let z=q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0-2.0*(y*y+z*z),2.0*(x*y+qw*z),2.0*(x*z-qw*y)),
        vec3<f32>(2.0*(x*y-qw*z),1.0-2.0*(x*x+z*z),2.0*(y*z+qw*x)),
        vec3<f32>(2.0*(x*z+qw*y),2.0*(y*z-qw*x),1.0-2.0*(x*x+y*y)));
    let fx=f(4u); let fy=f(5u); let cx=f(6u); let cy=f(7u);
    let u=fx*c.x/d; let v=-fy*c.y/d;
    let xlo=-0.15*f32(camera_word(0u))-cx; let xhi=1.15*f32(camera_word(0u))-cx;
    let ylo=-0.15*f32(camera_word(1u))-cy; let yhi=1.15*f32(camera_word(1u))-cy;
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
    // In the local rotation frame d(R D Rt) is a commutator. Its three
    // independent terms only involve off-diagonal entries and variance gaps.
    let projected_axes=jac*axes;
    let logs=row.scales;
    var torque:vec3<f32>;
    // Above 42 the squared scale approaches the FP32 exponent limit.
    if max(max(logs.x,logs.y),logs.z)>42.0 {
        torque=vec3<f32>(
            scaled_torque(logs.y,logs.z,projected_axes[2],projected_axes[1],gcov),
            scaled_torque(logs.z,logs.x,projected_axes[0],projected_axes[2],gcov),
            scaled_torque(logs.x,logs.y,projected_axes[1],projected_axes[0],gcov));
    } else {
        let local=transpose(projected_axes)*(gcov*projected_axes);
        torque=vec3<f32>(
            local[1].z*variance_delta(logs.y,logs.z,scales.y,scales.z),
            local[2].x*variance_delta(logs.z,logs.x,scales.z,scales.x),
            local[0].y*variance_delta(logs.x,logs.y,scales.x,scales.y));
    }
    let scale_g=vec3<f32>(dot(gk[0],axes[0]),dot(gk[1],axes[1]),dot(gk[2],axes[2]))*scales;
    let d2=d*d;
    let gcam=vec3<f32>(
        pixel_g.x*fx/d+gj[2].x*mu*fx/d2,
        -pixel_g.y*fy/d-gj[2].y*mv*fy/d2,
        (pixel_g.x*u+pixel_g.y*v)/d+(gj[0].x*fx-gj[1].y*fy+gj[2].x*(mu*u+cu)+gj[2].y*(mv*v+cv))/d2
    )+ray_g*c/ray;
    let mean_g=transpose(view)*gcam;
    let qv=q.yzw;
    // q * (0, torque) is already tangent to the unit quaternion.
    let quat_g=vec4<f32>(-dot(qv,torque),qw*torque+cross(qv,torque))*(4.0/qnorm);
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
        if !projection_finite(projected_value(out+word)) { invalidate(out); }
    }
}
