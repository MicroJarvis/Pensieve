// spirula-shader: view-color version: 1
// FP32 stored SH0-4/SB0-8. Input132/source, output129/source.
struct Params { count:u32, a:u32, b:u32, c:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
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
 let i=gid.x;if i>=p.count{return;}let at=132u*i;let o=129u*i;
 for(var j=0u;j<129u;j++){put(o+j,0.0);}
 // negative active degree is an explicitly culled source: no color evaluation.
 if f(at)<0.0{return;}
 let degree=u32(f(at));let lobes=u32(f(at+1u));let base=u32(f(at+2u));let k=degree*(degree+2u);
 let dependent=degree>0u||lobes>0u;var inv=0.0;if dependent{inv=inverseSqrt(dot(v(at+3u),v(at+3u)));}
 let dir=v(at+3u)*inv;let basis=sh_basis(dir);let dc=v(at+6u);let upstream=v(at+9u);
 var raw=dc*0.2820948;
 for(var cell=0u;cell<k;cell++){raw+=v(at+12u+3u*cell)*basis[cell].x;}
 var color=max(raw+vec3<f32>(0.5),vec3<f32>(0.0));
 let g=select(vec3<f32>(0.0),upstream,raw>=vec3<f32>(-0.5));
 let gdc=g*0.2820948;var gu=vec3<f32>(0.0);
 for(var cell=0u;cell<k;cell++){
  let b=basis[cell];let coeff=v(at+12u+3u*cell);let gc=g*b.x;
  for(var a=0u;a<3u;a++){put(o+9u+3u*cell+a,gc[a]);}gu+=b.yzw*dot(coeff,g);
 }
 for(var l=0u;l<lobes;l++){
  let off=at+12u+3u*(base+2u*l);let rgb=v(off);let tpb=v(off+3u);
  let st=sin(tpb.x);let ct=cos(tpb.x);let sp=sin(tpb.y);let cp=cos(tpb.y);
  let axis=vec3<f32>(st*cp,st*sp,ct);let d=dot(dir,axis);if !(d>0.0){continue;}
  let n=4.0*exp(tpb.z);let ld=log(d);let weight=exp(n*ld);
  let amp=vec3<f32>(softplus(rgb.x),softplus(rgb.y),softplus(rgb.z));
  color+=amp*pow(d,n);let grgb=(upstream*weight)/(vec3<f32>(1.0)+exp(-6.931472*rgb));
  let s=dot(upstream,amp);let sl=select(ld,max(ld,-6.9077554),n<1.0);let slope=s*n*exp((n-1.0)*sl);
  gu+=axis*slope;
  let gtpb=vec3<f32>(slope*dot(dir,vec3<f32>(ct*cp,ct*sp,-st)),slope*(dir.y*st*cp-dir.x*st*sp),s*weight*n*ld);
  for(var a=0u;a<3u;a++){put(o+9u+3u*(base+2u*l)+a,grgb[a]);put(o+12u+3u*(base+2u*l)+a,gtpb[a]);}
 }
 var gd=vec3<f32>(0.0);if dependent{gd=(gu-dir*dot(gu,dir))*inv;}
 for(var a=0u;a<3u;a++){put(o+a,color[a]);put(o+3u+a,gdc[a]);put(o+6u+a,gd[a]);}
}
