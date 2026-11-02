// spirula-shader: native-rgb-loss version: 1
// uniform16 + readonly input + readwrite per-pixel results. No float atomics.
struct Params { count:u32,unused0:u32,unused1:u32,unused2:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
fn f(i:u32)->f32{return bitcast<f32>(src[i]);}
fn yuv(c:vec3<f32>)->vec3<f32>{return vec3<f32>(.299*c.x+.587*c.y+.114*c.z,-.14713*c.x-.28886*c.y+.436*c.z,.615*c.x-.51499*c.y-.10001*c.z);}
@compute @workgroup_size(64)
fn pixels(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let o=i*6u;for(var j=0u;j<6u;j++){dst[o+j]=0u;}
 let s=16u+8u*i;let a=vec3<f32>(f(s),f(s+1u),f(s+2u));let b=vec3<f32>(f(s+3u),f(s+4u),f(s+5u));
 let sat=f(6u);if (src[7u]!=0u&&src[s+6u]==0u)||(sat>0.0&&all(a>vec3<f32>(sat))&&all(b>vec3<f32>(sat))){return;}
 let d=a-b;let uv=yuv(a)-yuv(b);
 let v=f(0u)*(abs(d.x)+abs(d.y)+abs(d.z))/3.0+f(1u)*dot(d,d)/3.0+f(2u)*abs(uv.x)+f(3u)*uv.x*uv.x+f(4u)*uv.y*uv.y+f(5u)*uv.z*uv.z;
 let dy=f(2u)*sign(uv.x)+2.0*f(3u)*uv.x;let du=2.0*f(4u)*uv.y;let dv=2.0*f(5u)*uv.z;
 let g=(f(0u)*sign(d)+2.0*f(1u)*d)/3.0+vec3<f32>(.299*dy-.14713*du+.615*dv,.587*dy-.28886*du-.51499*dv,.114*dy+.436*du-.10001*dv);
 dst[o]=bitcast<u32>(v);dst[o+1u]=bitcast<u32>(clamp(dot(d,d)/3.0,0.0,1.0));dst[o+2u]=1u;
 dst[o+3u]=bitcast<u32>(g.x);dst[o+4u]=bitcast<u32>(g.y);dst[o+5u]=bitcast<u32>(g.z);
}
