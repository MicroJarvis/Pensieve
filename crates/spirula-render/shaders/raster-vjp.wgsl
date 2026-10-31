// spirula-shader: raster-vjp version: 1
// Composite ABI + eight gradient words/pixel; full-source atomic output16*(N+1).
struct Params { count:u32, sources:u32, pairs:u32, unused:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<atomic<u32>>;
fn f(i:u32)->f32 {return bitcast<f32>(src[i]);}
fn v3(i:u32)->vec3<f32> {return vec3<f32>(f(i),f(i+1u),f(i+2u));}
fn finite(v:f32)->bool {return abs(v)<=3.402823466e38;}
fn soff()->u32 {return 16u+16u*p.sources;}
fn roff()->u32 {return soff()+4u*p.pairs;}
fn counters()->u32 {return 16u*p.sources;}
fn invalid(){atomicOr(&dst[counters()+15u],1u);}
fn add_float(at:u32,value:f32) {
    if value==0.0 {return;}
    if !finite(value) {invalid();return;}
    var old=atomicLoad(&dst[at]);var retries=0u;
    loop {
        let sum=bitcast<f32>(old)+value;
        if !finite(sum) {invalid();return;}
        let exchanged=atomicCompareExchangeWeak(&dst[at],old,bitcast<u32>(sum));
        if exchanged.exchanged {break;}
        old=exchanged.old_value;retries++;
    }
    atomicMax(&dst[counters()+4u],retries);
}
fn alpha(at:u32,px:vec2<f32>)->vec2<f32> {
    let cov=v3(at+6u);let det=cov.x*cov.z-cov.y*cov.y;
    let delta=vec2<f32>(f(at),f(at+1u))-px;
    let sigma=0.5*((cov.z/det)*delta.x*delta.x+(cov.x/det)*delta.y*delta.y)
        -(cov.y/det)*delta.x*delta.y;
    if !finite(det)||det<=0.0||!finite(sigma) {invalid();return vec2<f32>(0.0);}
    if sigma<0.0 {return vec2<f32>(0.0);}
    let raw=f(at+9u)*exp(-sigma);
    if !finite(raw) {invalid();return vec2<f32>(0.0);}
    return vec2<f32>(min(raw,0.999),raw);
}
@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;if i>p.sources {return;}
    for(var k=0u;k<16u;k++){atomicStore(&dst[16u*i+k],0u);}
}
@compute @workgroup_size(64)
fn raster_vjp(@builtin(global_invocation_id) gid:vec3<u32>) {
    let pixel=gid.x;if pixel>=p.count {return;}
    atomicAdd(&dst[counters()+3u],1u);
    let w=src[0];let ts=src[2];let tx=src[3];
    let x=pixel%w;let y=pixel/w;
    let tile=(y/ts)*tx+x/ts;
    let begin=src[roff()+2u*tile];let count=src[roff()+2u*tile+1u];
    let cutoff=f(4u);let early=f(5u);
    let px=vec2<f32>(f32(x)+0.5,f32(y)+0.5);
    var T=1.0;var depth_acc=0.0;var last=begin;
    // Replay the production acceptance branches and find the last accepted
    // pair. Backward reconstructs T_before instead of keeping a per-pixel stack.
    for(var j=begin;j<begin+count;j++) {
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        let a=alpha(at,px).x;
        if a<=cutoff {atomicAdd(&dst[counters()+1u],1u);continue;}
        let next_T=T*(1.0-a);
        if next_T<=early {atomicAdd(&dst[counters()+2u],1u);break;}
        depth_acc+=f(at+3u)*a*T;T=next_T;last=j+1u;
    }
    let go=src[12]+8u*pixel;let grgb=v3(go);let galpha=f(go+3u);let gdepth=f(go+4u);
    let weight=1.0-T;let denom=max(weight,1e-10);let gd=gdepth/denom;
    var gt=dot(grgb,v3(9u))-galpha;
    if weight>1e-10 {gt+=gdepth*depth_acc/(weight*weight);}
    var j=last;
    loop {
        if j<=begin {break;}j--;
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        let coverage=alpha(at,px);let a=coverage.x;
        if a<=cutoff {continue;}
        let before=T/(1.0-a);let vis=before*a;
        let dvis=dot(grgb,v3(at+10u))+gd*f(at+3u);
        let da=(dvis-gt)*before;
        let next_gt=gt*(1.0-a)+dvis*a;
        let out=16u*source;
        add_float(out,grgb.x*vis);add_float(out+1u,grgb.y*vis);add_float(out+2u,grgb.z*vis);
        add_float(out+9u,gd*vis);
        atomicAdd(&dst[out+12u],1u);atomicMax(&dst[out+13u],bitcast<u32>(vis));
        atomicAdd(&dst[counters()],1u);
        if coverage.y<0.999 {
            let cov=v3(at+6u);let det=cov.x*cov.z-cov.y*cov.y;
            let delta=vec2<f32>(f(at),f(at+1u))-px;
            let conic_delta=vec2<f32>(cov.z*delta.x-cov.y*delta.y,cov.x*delta.y-cov.y*delta.x)/det;
            let gsigma=-da*a;let gcenter=gsigma*conic_delta;
            add_float(out+3u,da*coverage.y/f(at+9u));
            add_float(out+4u,gcenter.x);add_float(out+5u,gcenter.y);
            add_float(out+6u,-0.5*gsigma*conic_delta.x*conic_delta.x);
            add_float(out+7u,-gsigma*conic_delta.x*conic_delta.y);
            add_float(out+8u,-0.5*gsigma*conic_delta.y*conic_delta.y);
            add_float(out+10u,abs(gcenter.x));add_float(out+11u,abs(gcenter.y));
        }
        T=before;gt=next_gt;
    }
}
