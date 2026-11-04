// spirula-shader: raster-score version: 1
// Pixel score → per-source densify accum (Max/Sum/Avg). Layout mirrors
// compositing pack_input; score map is appended as one f32 per pixel.
// Output: 8 words/source + 8 global counter words.
struct Params { count:u32, sources:u32, pairs:u32, mode:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<atomic<u32>>;
fn f(i:u32)->f32 {return bitcast<f32>(src[i]);}
fn finite(v:f32)->bool {return abs(v)<=3.402823466e38;}
fn soff()->u32 {return 16u+16u*p.sources;}
fn roff()->u32 {return soff()+4u*p.pairs;}
fn moff()->u32 {return src[12];}
fn counters()->u32 {return 8u*p.sources;}
fn invalid(){atomicOr(&dst[counters()+7u],1u);}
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
// Signed f32 max via value-domain max(), then CAS on bits. Cleared lane is 0
// (matches C++ zero-init atomicMax/fmaxf): an all-negative map stays 0.
fn max_float(at:u32,value:f32) {
    if !finite(value) {invalid();return;}
    var old=atomicLoad(&dst[at]);var retries=0u;
    loop {
        let cur=bitcast<f32>(old);
        let nxt=max(cur,value);
        if nxt==cur {break;}
        let exchanged=atomicCompareExchangeWeak(&dst[at],old,bitcast<u32>(nxt));
        if exchanged.exchanged {break;}
        old=exchanged.old_value;retries++;
    }
    atomicMax(&dst[counters()+4u],retries);
}
fn alpha(at:u32,px:vec2<f32>)->f32 {
    let cov=vec3<f32>(f(at+6u),f(at+7u),f(at+8u));
    let det=cov.x*cov.z-cov.y*cov.y;
    let delta=vec2<f32>(f(at),f(at+1u))-px;
    let sigma=0.5*((cov.z/det)*delta.x*delta.x+(cov.x/det)*delta.y*delta.y)
        -(cov.y/det)*delta.x*delta.y;
    if !finite(det)||det<=0.0||!finite(sigma) {invalid();return 0.0;}
    if sigma<0.0 {return 0.0;}
    let raw=f(at+9u)*exp(-sigma);
    if !finite(raw) {invalid();return 0.0;}
    return min(raw,0.999);
}
@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;if i>p.sources {return;}
    for(var k=0u;k<8u;k++){atomicStore(&dst[8u*i+k],0u);}
}
@compute @workgroup_size(64)
fn raster_score(@builtin(global_invocation_id) gid:vec3<u32>) {
    let pixel=gid.x;if pixel>=p.count {return;}
    atomicAdd(&dst[counters()+3u],1u);
    let w=src[0];let ts=src[2];let tx=src[3];
    let x=pixel%w;let y=pixel/w;
    let tile=(y/ts)*tx+x/ts;
    let begin=src[roff()+2u*tile];let count=src[roff()+2u*tile+1u];
    let cutoff=f(4u);let early=f(5u);
    let px=vec2<f32>(f32(x)+0.5,f32(y)+0.5);
    let map_v=f(moff()+pixel);
    if !finite(map_v) {invalid();return;}
    var T=1.0;
    for(var j=begin;j<begin+count;j++) {
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        let a=alpha(at,px);
        if a<=cutoff {atomicAdd(&dst[counters()+1u],1u);continue;}
        let next_T=T*(1.0-a);
        if !finite(next_T) {invalid();return;}
        if next_T<=early {atomicAdd(&dst[counters()+2u],1u);break;}
        let vis=a*T;
        let term=map_v*vis;
        let out=8u*source;
        if p.mode==1u {max_float(out,term);}
        else {
            add_float(out,term);
            if p.mode==3u {add_float(out+1u,vis);}
        }
        // max_weight = peak alpha*T (non-negative → bit atomicMax ok)
        atomicMax(&dst[out+2u],bitcast<u32>(vis));
        atomicAdd(&dst[out+3u],1u);
        atomicAdd(&dst[counters()],1u);
        T=next_T;
    }
}
