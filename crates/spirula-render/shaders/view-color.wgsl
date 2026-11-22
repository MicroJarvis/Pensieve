// spirula-shader: view-color version: 2
// FP32 stored SH0-4/SB0-8. Rows have 12 or 9 header words plus the shared coefficient stride.
struct Params { count:u32, row_words:u32, b:u32, c:u32 }
struct ProjectedParams { rows:Params, offset:vec4<f32>, basis:vec4<u32> }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(0) var<uniform> projected:ProjectedParams;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
@group(0) @binding(3) var<storage,read> metadata:array<u32>;
@group(0) @binding(4) var<storage,read> raster:array<u32>;
fn f(i:u32)->f32 {return bitcast<f32>(src[i]);}
fn v(i:u32)->vec3<f32> {return vec3<f32>(f(i),f(i+1u),f(i+2u));}
fn put(i:u32,x:f32){dst[i]=bitcast<u32>(x);}
fn jc(v:f32)->vec4<f32>{return vec4<f32>(v,0.0,0.0,0.0);}
fn ja(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{return a+b;}
fn js(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{return a-b;}
fn jm(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{return vec4<f32>(a.x*b.x,a.yzw*b.x+b.yzw*a.x);}
fn sh_basis(dir:vec3<f32>)->array<vec4<f32>,24>{
 let x=vec4<f32>(dir.x,1.0,0.0,0.0);let y=vec4<f32>(dir.y,0.0,1.0,0.0);let z=vec4<f32>(dir.z,0.0,0.0,1.0);
 let z2=jm(z,z);
 let c1=js(jm(x,x),jm(y,y));
 let s1=jm(jm(x,y),jc(2.0));
 let c2=js(jm(x,c1),jm(y,s1));
 let s2=ja(jm(x,s1),jm(y,c1));
 let c3=js(jm(x,c2),jm(y,s2));
 let s3=ja(jm(x,s2),jm(y,c2));
 let b6=js(jm(z2,jc(0.9461746957575601)),jc(0.3153915652525201));
 let b12=jm(z,js(jm(z2,jc(1.865881662950577)),jc(1.119528997770346)));
 let t0c=ja(jm(z2,js(jc(0.0),jc(2.285228997322329))),jc(0.4570457994644658));
 let t0d=jm(z,ja(jm(z2,js(jc(0.0),jc(4.683325804901025))),jc(2.007139630671868)));
 let t1c=js(jm(z2,jc(3.31161143515146)),jc(0.47308734787878));
 return array<vec4<f32>,24>(jm(y,js(jc(0.0),jc(0.48860251190292))),jm(z,jc(0.48860251190292)),jm(x,js(jc(0.0),jc(0.48860251190292))),jm(s1,jc(0.5462742152960395)),jm(jm(y,z),js(jc(0.0),jc(1.092548430592079))),b6,jm(jm(x,z),js(jc(0.0),jc(1.092548430592079))),jm(c1,jc(0.5462742152960395)),jm(s2,js(jc(0.0),jc(0.5900435899266435))),jm(jm(s1,z),jc(1.445305721320277)),jm(y,t0c),b12,jm(x,t0c),jm(jm(c1,z),jc(1.445305721320277)),jm(c2,js(jc(0.0),jc(0.5900435899266435))),jm(s3,jc(0.6258357354491763)),jm(jm(s2,z),js(jc(0.0),jc(1.770130769779931))),jm(s1,t1c),jm(y,t0d),js(jm(jm(z,b12),jc(1.984313483298443)),jm(b6,jc(1.006230589874905))),jm(x,t0d),jm(c1,t1c),jm(jm(c2,z),js(jc(0.0),jc(1.770130769779931))),jm(c3,jc(0.6258357354491763)));
}
fn softplus(x:f32)->f32{let b=6.931472*x;return (max(b,0.0)+log(1.0+exp(-abs(b))))/6.931472;}
@compute @workgroup_size(64)
fn view_color(@builtin(global_invocation_id) gid:vec3<u32>){
 let row = gid.x;
 if row >= p.count { return; }
 let input_words = 12u + p.row_words;
 let output_words = 9u + p.row_words;
 let at = input_words * row;
 let o = output_words * row;
 for (var column = 0u; column < output_words; column++) { put(o + column, 0.0); }
 // negative active degree is an explicitly culled source: no color evaluation.
 if f(at)<0.0{return;}
 evaluate(o, at+12u, u32(f(at)), u32(f(at+1u)), u32(f(at+2u)), v(at+3u), v(at+6u), v(at+9u), true);
}
@compute @workgroup_size(64)
fn view_color_resident(@builtin(global_invocation_id) gid:vec3<u32>){
 let row=gid.x;if row>=p.count{return;}
 let backward=(p.c&1u)!=0u;
 let entry=8u+row*select(1u,4u,backward);
 var upstream=vec3<f32>(0.0);
 if backward {
  upstream=vec3<f32>(bitcast<f32>(metadata[entry+1u]),bitcast<f32>(metadata[entry+2u]),bitcast<f32>(metadata[entry+3u]));
 }
 resident_from_metadata(row,backward,metadata[entry]!=0u,upstream);
}
@compute @workgroup_size(64)
fn view_color_device_raster(@builtin(global_invocation_id) gid:vec3<u32>){
 let row=gid.x;if row>=p.count{return;}
 let visible=(metadata[8u+row/32u] & (1u << (row%32u)))!=0u;
 let source=16u*(p.b+row);
 let upstream=vec3<f32>(bitcast<f32>(raster[source]),bitcast<f32>(raster[source+1u]),bitcast<f32>(raster[source+2u]));
 resident_from_metadata(row,true,visible,upstream);
}
@compute @workgroup_size(64)
fn view_color_projected(@builtin(global_invocation_id) gid:vec3<u32>){
 let row=gid.x;
 let params=projected.rows;
 if row>=params.count{return;}
 let visible=metadata[params.b+row]!=0xffffffffu;
 resident_row(params,row,false,visible,vec3<f32>(0.0),projected.offset.xyz,projected.basis.xyz);
}
@compute @workgroup_size(64)
fn view_color_projected_raster(@builtin(global_invocation_id) gid:vec3<u32>){
 let row=gid.x;
 let params=projected.rows;
 if row>=params.count{return;}
 let visible=metadata[params.b+row]!=0xffffffffu;
 let source=select(3u*row,16u*(params.b+row),(params.c&1u)!=0u);
 let upstream=vec3<f32>(bitcast<f32>(raster[source]),bitcast<f32>(raster[source+1u]),bitcast<f32>(raster[source+2u]));
 resident_row(params,row,true,visible,upstream,projected.offset.xyz,projected.basis.xyz);
}
@group(0) @binding(5) var<storage,read> slots:array<u32>;
@compute @workgroup_size(64)
fn view_color_compact_raster(@builtin(global_invocation_id) gid:vec3<u32>){
 let row=gid.x;
 let params=projected.rows;
 if row>=params.count{return;}
 let id=params.b+row;
 let rank=slots[id];
 let visible=rank!=0xffffffffu;
 var upstream=vec3<f32>(0.0);
 if visible{
  let slot=rank+slots[arrayLength(&metadata)+id/64u];
  let source=16u*slot;
  upstream=vec3<f32>(bitcast<f32>(raster[source]),bitcast<f32>(raster[source+1u]),bitcast<f32>(raster[source+2u]));
 }
 resident_row(params,row,true,visible,upstream,projected.offset.xyz,projected.basis.xyz);
}
fn resident_from_metadata(row:u32, backward:bool, visible:bool, upstream:vec3<f32>){
 let offset=vec3<f32>(bitcast<f32>(metadata[0]),bitcast<f32>(metadata[1]),bitcast<f32>(metadata[2]));
 resident_row(p,row,backward,visible,upstream,offset,vec3<u32>(metadata[3],metadata[4],metadata[5]));
}
fn resident_row(params:Params, row:u32, backward:bool, visible:bool, upstream:vec3<f32>, offset:vec3<f32>, basis:vec3<u32>){
 let output_words=select(3u,9u+params.row_words,backward);
 let o=row*output_words;
 for(var column=0u;column<output_words;column++){put(o+column,0.0);}
 if !visible{return;}
 let id=params.b+row;
 let split_count=params.c>>1u;
 let at=id*select(4u*(14u+params.row_words)+4u,48u,split_count!=0u);
 let color=select(at+11u,48u*split_count+id*(3u+params.row_words),split_count!=0u);
 let direction=v(at)+offset;
 let degree=basis.x;let lobes=basis.y;let base=basis.z;
 let norm=dot(direction,direction);
 if !all(abs(direction)<=vec3<f32>(3.402823466e38)) ||
    !all(abs(upstream)<=vec3<f32>(3.402823466e38)) ||
    ((degree>0u||lobes>0u)&&!(norm>0.0&&norm<=3.402823466e38)) {
  dst[o]=0x7fc00000u;
  return;
 }
 evaluate(o,color+3u,degree,lobes,base,direction,v(color),upstream,backward);
}
fn evaluate(o:u32, coefficients:u32, degree:u32, lobes:u32, base:u32, direction:vec3<f32>, dc:vec3<f32>, upstream:vec3<f32>, backward:bool){
 let k=degree*(degree+2u);
 let dependent=degree>0u||lobes>0u;var inv=0.0;if dependent{inv=inverseSqrt(dot(direction,direction));}
 let dir=direction*inv;let basis=sh_basis(dir);
 var raw=dc*0.2820948;
 for(var cell=0u;cell<k;cell++){raw+=v(coefficients+3u*cell)*basis[cell].x;}
 var color=max(raw+vec3<f32>(0.5),vec3<f32>(0.0));
 let g=select(vec3<f32>(0.0),upstream,raw>=vec3<f32>(-0.5));
 let gdc=g*0.2820948;var gu=vec3<f32>(0.0);
 if backward {for(var cell=0u;cell<k;cell++){
  let b=basis[cell];let coeff=v(coefficients+3u*cell);let gc=g*b.x;
  for(var a=0u;a<3u;a++){put(o+9u+3u*cell+a,gc[a]);}gu+=b.yzw*dot(coeff,g);
 }}
 for(var l=0u;l<lobes;l++){
  let off=coefficients+3u*(base+2u*l);let rgb=v(off);let tpb=v(off+3u);
  let st=sin(tpb.x);let ct=cos(tpb.x);let sp=sin(tpb.y);let cp=cos(tpb.y);
  let axis=vec3<f32>(st*cp,st*sp,ct);let d=dot(dir,axis);if !(d>0.0){continue;}
  let n=4.0*exp(tpb.z);let ld=log(d);let weight=exp(n*ld);
  let amp=vec3<f32>(softplus(rgb.x),softplus(rgb.y),softplus(rgb.z));
  color+=amp*pow(d,n);
  if !backward{continue;}
  let grgb=(upstream*weight)/(vec3<f32>(1.0)+exp(-6.931472*rgb));
  let s=dot(upstream,amp);let sl=select(ld,max(ld,-6.9077554),n<1.0);let slope=s*n*exp((n-1.0)*sl);
  gu+=axis*slope;
  let gtpb=vec3<f32>(slope*dot(dir,vec3<f32>(ct*cp,ct*sp,-st)),slope*(dir.y*st*cp-dir.x*st*sp),s*weight*n*ld);
  for(var a=0u;a<3u;a++){put(o+9u+3u*(base+2u*l)+a,grgb[a]);put(o+12u+3u*(base+2u*l)+a,gtpb[a]);}
 }
 var gd=vec3<f32>(0.0);if dependent{gd=(gu-dir*dot(gu,dir))*inv;}
 for(var a=0u;a<3u;a++){
  put(o+a,color[a]);
  if backward {put(o+3u+a,gdc[a]);put(o+6u+a,gd[a]);}
 }
}
