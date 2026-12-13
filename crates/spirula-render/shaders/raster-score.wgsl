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
fn micro_bit(x: u32, y: u32) -> u32 { return 1u << (2u * (y / 8u % 2u) + x / 8u % 2u); }
fn moff()->u32 {return src[12];}
fn counters()->u32 {return 8u*p.sources;}
fn score_at(pixel:u32)->f32 {
    if (src[13] & 2u) == 0u { return f(moff()+pixel); }
    let value = f(moff()+8u*pixel+5u);
    if (src[13] & 4u) == 0u || !finite(value) { return value; }
    let positive = select(0.0, value, value >= 1.17549435e-38);
    return positive * positive;
}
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
// Max is order-invariant for finite terms and a zero initial lane. Keep the
// pixel-parallel path; an 8x8 serial sum would add work without changing Max.
fn raster_max(pixel:u32) {
    if pixel>=p.count {return;}
    atomicAdd(&dst[counters()+3u],1u);
    let w=src[0];let ts=src[2];let tx=src[3];
    let x=pixel%w;let y=pixel/w;
    let tile=(y/ts)*tx+x/ts;
    let begin=src[roff()+2u*tile];let count=src[roff()+2u*tile+1u];
    let cutoff=f(4u);let early=f(5u);
    let px=vec2<f32>(f32(x)+0.5,f32(y)+0.5);
    let map_v=score_at(pixel);
    if !finite(map_v) {invalid();return;}
    var T=1.0;
    let micro = micro_bit(x, y);
    for(var j=begin;j<begin+count;j++) {
        if src[15] != 0u && (src[soff() + 4u * j] & micro) == 0u { continue; }
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        let a=alpha(at,px);
        if a<=cutoff {atomicAdd(&dst[counters()+1u],1u);continue;}
        let next_T=T*(1.0-a);
        if !finite(next_T) {invalid();return;}
        if next_T<=early {atomicAdd(&dst[counters()+2u],1u);break;}
        let vis=a*T;let out=8u*source;
        max_float(out,map_v*vis);
        if (src[13]&1u)!=0u {atomicMax(&dst[out+2u],bitcast<u32>(vis));}
        atomicAdd(&dst[out+3u],1u);atomicAdd(&dst[counters()],1u);
        T=next_T;
    }
}
// Match the original backward's 8x8 pixel-order partials before global CAS.
// Bin sizes below 8 remain supported as smaller diagnostic groups.
var<workgroup> terms:array<f32,64>;
var<workgroup> weights:array<f32,64>;
var<workgroup> accepted:array<u32,64>;
@compute @workgroup_size(64)
fn raster_score(@builtin(workgroup_id) group:vec3<u32>,
                @builtin(local_invocation_index) lane:u32,
                @builtin(global_invocation_id) gid:vec3<u32>) {
    if p.mode==1u {raster_max(gid.x);return;}
    let w=src[0];let h=src[1];let ts=src[2];let tx=src[3];
    let edge=min(ts,8u);let gx=(w+edge-1u)/edge;
    let bx=(group.x%gx)*edge;let by=(group.x/gx)*edge;
    let x=bx+lane%edge;let y=by+lane/edge;
    let in_image=lane<edge*edge && x<w && y<h;
    let tile=(by/ts)*tx+bx/ts;
    let begin=src[roff()+2u*tile];let count=src[roff()+2u*tile+1u];
    let cutoff=f(4u);let early=f(5u);
    let px=vec2<f32>(f32(x)+0.5,f32(y)+0.5);
    var map_v=0.0;var live=in_image;
    if in_image {
        atomicAdd(&dst[counters()+3u],1u);
        map_v=score_at(y*w+x);
        if !finite(map_v) {invalid();live=false;}
    }
    var T=1.0;
    let micro = micro_bit(bx, by);
    for(var j=begin;j<begin+count;j++) {
        if src[15] != 0u && (src[soff() + 4u * j] & micro) == 0u { continue; }
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        var vis=0.0;var contributes=0u;
        if live {
            let a=alpha(at,px);
            if a<=cutoff {atomicAdd(&dst[counters()+1u],1u);}
            else {
                let next_T=T*(1.0-a);
                if !finite(next_T) {invalid();live=false;}
                else if next_T<=early {
                    atomicAdd(&dst[counters()+2u],1u);live=false;
                } else {vis=a*T;T=next_T;contributes=1u;}
            }
        }
        terms[lane]=map_v*vis;
        weights[lane]=vis;
        accepted[lane]=contributes;
        workgroupBarrier();
        if lane==0u {
            var num=0.0;var den=0.0;var peak=0.0;var contributors=0u;
            for(var k=0u;k<edge*edge;k++) {
                if p.mode==1u {num=max(num,terms[k]);}
                else {num+=terms[k];}
                den+=weights[k];peak=max(peak,weights[k]);contributors+=accepted[k];
            }
            let out=8u*source;
            if p.mode==1u {max_float(out,num);}
            else {add_float(out,num);if p.mode==3u {add_float(out+1u,den);}}
            if (src[13]&1u)!=0u {atomicMax(&dst[out+2u],bitcast<u32>(peak));}
            atomicAdd(&dst[out+3u],contributors);
            atomicAdd(&dst[counters()],contributors);
        }
        workgroupBarrier();
    }
}
