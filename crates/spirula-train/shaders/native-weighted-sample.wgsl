// spirula-shader: native-weighted-sample version: 1
// Params16 + read storage + read_write storage. Train-owned refinement draw.
// Input: [weight0,weight1,mask]*N. State: [key,source,hash,flags]*N,
// then 16*ceil(N/64) histogram/prefix words. Eight stable LSD radix rounds.
struct Params { count:u32, seed:u32, shift:u32, use_mask:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
var<workgroup> hist:array<atomic<u32>,16>;
var<workgroup> digits:array<u32,64>;

fn hash3(a:u32,b:u32,c:u32)->u32 {
    var h=a*0x01000193u;h=(h<<16u)|(h>>16u);
    h=(h^b)*0x01000193u;h=(h<<16u)|(h>>16u);
    h=(h^c)*0x01000193u;
    h=(h^(h>>15u))*0x85ebca6bu;
    h=(h^(h>>13u))*0xc2b2ae35u;
    return h^(h>>16u);
}
fn groups()->u32 {return (p.count+63u)/64u;}
fn hoff()->u32 {return 4u*p.count;}
fn digit(i:u32)->u32 {return (src[4u*i]>>p.shift)&15u;}
fn copy_record(i:u32) {
    if i<p.count {for(var j=0u;j<4u;j++){dst[4u*i+j]=src[4u*i+j];}}
}

@compute @workgroup_size(64)
fn keys(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;if i>=p.count{return;}
    // Native hash coordinates stay 256-wide even though WGSL dispatch is 64.
    let h=hash3(p.seed,i/256u,i%256u);
    let u=f32(h)*(1.0/4294967296.0);
    let weight_bits=src[3u*i];let weight=bitcast<f32>(weight_bits);
    var bits=0u;var flags=0u;
    if (weight_bits & 0x7fffffffu) >= 0x7f800000u || weight < 0.0 {
        flags = 2u;
    } else if p.use_mask!=0u && src[3u*i+2u]==0u {
        bits=0u; // Native assignment is +0; do not preserve division's -0.
    } else {
        let denominator=log(max(1.0-u,1e-30));
        // IEEE boundary bits are explicit: GPU fast-math may erase signed
        // zero or assume finite division. No finite log/key is replaced.
        if denominator==0.0 {
            if (weight_bits&0x7fffffffu)==0u {flags=2u;}
            bits=0x7f800000u;
        } else if (weight_bits&0x7fffffffu)==0u {
            bits=weight_bits^0x80000000u;
        } else {
            bits=bitcast<u32>(weight/denominator);
            if (bits&0x7fffffffu)>0x7f800000u {flags=2u;}
        }
    }
    if bitcast<f32>(bits)<0.0 {flags=flags|1u;}
    var flip=0x80000000u;if (bits>>31u)!=0u {flip=0xffffffffu;}
    dst[4u*i]=bits^flip;dst[4u*i+1u]=i;dst[4u*i+2u]=h;dst[4u*i+3u]=flags;
}

@compute @workgroup_size(64)
fn histogram(@builtin(global_invocation_id) gid:vec3<u32>,
             @builtin(local_invocation_index) lid:u32,
             @builtin(workgroup_id) bid:vec3<u32>) {
    let i=gid.x;copy_record(i);
    if lid<16u {atomicStore(&hist[lid],0u);}
    workgroupBarrier();
    if i<p.count {atomicAdd(&hist[digit(i)],1u);}
    workgroupBarrier();
    if lid<16u {dst[hoff()+lid*groups()+bid.x]=atomicLoad(&hist[lid]);}
}

@compute @workgroup_size(64)
fn prefix(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;copy_record(i);
    if i<16u {
        var total=0u;
        for(var d=0u;d<i;d++) {
            for(var b=0u;b<groups();b++){total+=src[hoff()+d*groups()+b];}
        }
        for(var b=0u;b<groups();b++) {
            let at=hoff()+i*groups()+b;dst[at]=total;total+=src[at];
        }
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid:vec3<u32>,
           @builtin(local_invocation_index) lid:u32,
           @builtin(workgroup_id) bid:vec3<u32>) {
    let i=gid.x;var d=16u;if i<p.count {d=digit(i);}
    digits[lid]=d;workgroupBarrier();
    if i<p.count {
        var rank=0u;for(var j=0u;j<lid;j++){if digits[j]==d {rank++;}}
        let at=src[hoff()+d*groups()+bid.x]+rank;
        for(var j=0u;j<4u;j++){dst[4u*at+j]=src[4u*i+j];}
    }
}
