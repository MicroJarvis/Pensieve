// spirula-shader: native-update version: 1
// Pinned native fp32 optimizer, explicit Apple/MoltenVK post-scale profile.
// Layout: [parameters D, data gradients D, m1 D, m2 D, radius/step/visits/score].
struct Params { v: array<vec4<u32>,8> }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> input: array<u32>;
@group(0) @binding(2) var<storage,read_write> output: array<u32>;
var<private> r: array<f32,540>;
var<private> dim: u32;
const B1:f32=0.9; const B2:f32=0.999; const EPS:f32=1e-15; const C0:f32=0.28209479177387814;
fn word(i:u32)->u32 {return p.v[i/4u][i%4u];}
fn c(i:u32)->f32 {return bitcast<f32>(word(8u+i));}
fn flag(bit:u32)->bool {return (word(4u)&bit)!=0u;}
fn finite(x:f32)->bool{return (bitcast<u32>(x)&0x7f800000u)!=0x7f800000u;}
struct Dual {v:f32,g:vec3<f32>}
fn dc(x:f32)->Dual{return Dual(x,vec3(0.0));}
fn da(a:Dual,b:Dual)->Dual{return Dual(a.v+b.v,a.g+b.g);}
fn dn(a:Dual)->Dual{return Dual(-a.v,-a.g);}
fn ds(a:Dual,b:Dual)->Dual{return da(a,dn(b));}
fn dm(a:Dual,b:Dual)->Dual{return Dual(a.v*b.v,a.g*b.v+b.g*a.v);}
fn dd(a:Dual,b:Dual)->Dual{return Dual(a.v/b.v,(a.g*b.v-b.g*a.v)/(b.v*b.v));}
fn de(a:Dual)->Dual{let v=exp(a.v);return Dual(v,a.g*v);}
fn dl(a:Dual)->Dual{return Dual(log(a.v),a.g/a.v);}
fn dmax(a:Dual,b:Dual)->Dual{if a.v>b.v{return a;}if a.v<b.v{return b;}return Dual(a.v,0.5*(a.g+b.g));}
fn dmin(a:Dual,b:Dual)->Dual{return dn(dmax(dn(a),dn(b)));}
fn regscale(s:vec3<f32>,n:f32)->vec3<f32>{
 let a=dmax(Dual(s.x,vec3(1.0,0.0,0.0)),dc(-1e4));
 let b=dmax(Dual(s.y,vec3(0.0,1.0,0.0)),dc(-1e4));
 let z=dmax(Dual(s.z,vec3(0.0,0.0,1.0)),dc(-1e4));
 let hi=dmax(dmax(a,b),z);let lo=dmin(dmin(a,b),z);
 let shape=dm(dmax(de(dmin(ds(hi,lo),dc(80.0))),dc(c(9u))),dc(c(10u)/n));
 let mc=dm(da(da(dmax(a,dc(-40.0)),dmax(b,dc(-40.0))),dmax(z,dc(-40.0))),dc((c(12u)/n)*1e-2/3.0));
 let ex=de(dm(ds(a,hi),dc(2.0)));let ey=de(dm(ds(b,hi),dc(2.0)));let ez=de(dm(ds(z,hi),dc(2.0)));
 let sum=da(da(ex,ey),ez);
 let p1=dd(dmax(dmax(ex,ey),ez),sum);
 let p3=dmax(dd(dmin(dmin(ex,ey),ez),sum),dc(1e-30));
 let p2=dmax(ds(ds(dc(1.0),p1),p3),dc(1e-30));
 let entropy=de(dn(da(da(dm(p1,dl(p1)),dm(p2,dl(p2))),dm(p3,dl(p3)))));
 let er=da(dm(dmax(dn(dl(ds(entropy,dc(0.99999)))),dc(0.0)),dc(c(13u)/n)),dm(p3,dc(c(14u)/n)));
 return da(da(shape,mc),er).g;
}
fn moments(j:u32,g:f32)->vec2<f32>{
 let m=B1*r[2u*dim+j]+(1.0-B1)*g;
 let v=B2*r[3u*dim+j]+(1.0-B2)*g*g;
 r[2u*dim+j]=m;r[3u*dim+j]=v;
 return vec2(m,v);
}
fn adam(j:u32,g:f32,lr:f32,bc1:f32,bc2:f32)->f32{
 let mv=moments(j,g);
 return -(lr*(1.0/bc1))*mv.x/(sqrt(max(mv.y*(1.0/bc2),0.0))+EPS);
}
fn srgb_grad(x:f32)->f32{if x<0.0031308{return 12.92;}return 1.055*(1.0/2.4)*pow(x,1.0/2.4-1.0);}
fn rotation(q:vec4<f32>)->mat3x3<f32>{
 let w=q.x;let x=q.y;let y=q.z;let z=q.w;
 return mat3x3(vec3(1.0-2.0*(y*y+z*z),2.0*(x*y+w*z),2.0*(x*z-w*y)),
 vec3(2.0*(x*y-w*z),1.0-2.0*(x*x+z*z),2.0*(y*z+w*x)),
 vec3(2.0*(x*z+w*y),2.0*(y*z-w*x),1.0-2.0*(x*x+y*y)));
}
fn geometry_bias(step:f32)->vec2<f32>{
 return vec2(1.0-pow(B1,step),1.0-pow(B2,step));
}
// Explicit device arithmetic input for the independent CPU diagnostic. This
// runs the same typed intrinsic for arbitrary positive i32 steps, never a
// measured lookup table. The model update still evaluates its own intrinsic.
@compute @workgroup_size(64)
fn native_bias(@builtin(global_invocation_id) gid:vec3<u32>){
 let id=gid.x;if id>=word(0u){return;}
 let b=geometry_bias(f32(bitcast<i32>(input[id])));
 output[2u*id]=bitcast<u32>(b.x);output[2u*id+1u]=bitcast<u32>(b.y);
}
@compute @workgroup_size(64)
fn native_update(@builtin(global_invocation_id) gid:vec3<u32>){
 let id=gid.x;let n=word(0u);let cap=word(1u);if id>=cap{return;}
 dim=word(2u);let words=4u*dim+4u;let base=id*words;
 for(var j=0u;j<words;j++){r[j]=bitcast<f32>(input[base+j]);}
 if id<n{
 var step=f32(word(5u));if flag(8u){step=f32(bitcast<i32>(bitcast<u32>(r[4u*dim+1u])));}
 let bias=geometry_bias(step);let bc1=bias.x;let bc2=bias.y;
 let s0=vec3(r[7u],r[8u],r[9u]);let q=normalize(vec4(r[3u],r[4u],r[5u],r[6u]));let op0=r[10u];
 let rendered=r[dim+10u]!=0.0;let vis=bitcast<u32>(r[4u*dim+2u]);
 var missing=0u;if !rendered{missing=min((vis>>16u)+1u,65535u);}
 r[4u*dim+2u]=bitcast<f32>(min((vis&65535u)+select(0u,1u,rendered),65535u)|(missing<<16u));
 let regularize=!(flag(32u)&&!rendered);
 var gs=vec3(0.0);var gq=vec4(0.0);
 if regularize{gs=regscale(s0,f32(n));let norm=length(q);gq=q*((c(15u)/f32(n))*(1.0-1.0/norm)/norm);}
 gs+=c(7u)*vec3(r[dim+7u],r[dim+8u],r[dim+9u]);
 gq+=c(7u)*vec4(r[dim+3u],r[dim+4u],r[dim+5u],r[dim+6u]);
 let sig=1.0/(1.0+exp(-op0));let lin=0.5+0.25*op0;
 let dsig=sig*(1.0-sig);var dop=0.5*(dsig+0.25);if sig>lin{dop=dsig;}else if sig<lin{dop=0.25;}
 var go=c(7u)*r[dim+10u];if regularize{go+=(c(11u)/f32(n))*dop;}
 if regularize&&c(19u)>0.0&&r[4u*dim]>c(18u){
  let push=c(19u)*log2(r[4u*dim]/c(18u));let relative=exp((s0-max(max(s0.x,s0.y),s0.z))*2.0);
  for(var j=0u;j<3u;j++){gs[j]+=push*relative[j]*(sqrt(max(r[3u*dim+7u+j]/bc2,0.0))+EPS);}
 }
 for(var j=0u;j<3u;j++){r[7u+j]+=adam(7u+j,gs[j],c(2u),bc1,bc2);}
 gq-=dot(q,gq)*q;var newq=q;
 for(var j=0u;j<4u;j++){newq[j]+=adam(3u+j,gq[j],c(1u),bc1,bc2);}
 newq=normalize(newq);for(var j=0u;j<4u;j++){r[3u+j]=newq[j];}
 r[10u]+=adam(10u,go,c(3u),bc1,bc2);
 let gm=c(7u)*vec3(r[dim],r[dim+1u],r[dim+2u]);let s=vec3(r[7u],r[8u],r[9u]);
 r[4u*dim+3u]=exp(max(max(s.x,s.y),s.z))*length(gm);
 var vnum=gm;if flag(1u){let rot=rotation(q);vnum=(rot*(exp(s)*(transpose(rot)*gm)))*sqrt(2.0*log(max(255.0*sig,1.00001)));}
 for(var j=0u;j<3u;j++){
  var g2=gm[j];if flag(1u){g2=gm[j]*r[4u*dim]*0.6;}
  r[2u*dim+j]=B1*r[2u*dim+j]+(1.0-B1)*vnum[j];
  r[3u*dim+j]=B2*r[3u*dim+j]+(1.0-B2)*g2*g2;
  r[j]-=(c(0u)*(1.0/bc1))*r[2u*dim+j]/(sqrt(max(r[3u*dim+j]*(1.0/bc2),0.0))+EPS);
 }
 let tbc1=c(20u);let tbc2=c(21u);let op=max(1.0/(1.0+exp(-r[10u])),1e-12);
 let sh=word(3u);
 for(var j=11u;j<dim;j++){
  let isdc=j<14u;let width=select(dim-14u,3u,isdc);let cell=select(j-14u,j-11u,isdc);
  var stride=width;if flag(64u){stride=cap*width/n;}
  let column=(id*width+cell)%stride;
  var sb=!isdc&&j-14u>=sh;
  if !flag(2u){sb=!isdc&&dim-14u>sh&&column>=sh;}
  var lr=c(5u);if isdc{lr=c(4u);}else if sb{lr=c(6u);}
  var g=c(7u)*r[dim+j];let x=r[j];
  if flag(2u){
   if isdc{let off=0.5/C0;g+=(2.0*c(16u)/3.0)*max(x-off,0.0)+(2.0*c(16u)/3.0+2.0*c(17u)/(3.0*f32(n)))*min(x+off,0.0);}
   else if !sb{g+=(2.0*c(17u)/(f32(n)*f32(sh)))*x;}
   var color=C0*x+0.5;if !isdc{color=C0*r[11u+(j-14u)%3u]+0.5;}
   if flag(4u)&&!sb{g/=srgb_grad(color);}
   let mv=moments(j,g);
   var delta=-(lr/tbc1)*(mv.x/(sqrt(max(mv.y/tbc2,0.0))+EPS));
   if !sb{
    var rail=C0*sqrt(max(4.0*c(8u)*max(color,(1.0/255.0)*(1.0/255.0))/op,0.0));
    if isdc&&flag(4u){rail=C0*sqrt(max(2.0*c(8u)/op,0.0));}
    delta=clamp(delta,-rail,rail);
   }
   if !finite(delta){delta=0.0;}
   if isdc&&flag(4u){r[j]=(exp(0.5*(2.0*log(max(2.0*C0*x+1.0,1e-12))+delta))-1.0)*(0.5/C0);}
   else{r[j]=x+delta;}
  }else{
   if !finite(r[dim+j]){g=0.0;}
   if !sb{var reg_width=stride;if dim-14u>sh{reg_width=sh;}
    var decay=2.0*c(17u)/f32(n*reg_width);var off=0.0;
    if isdc{decay=2.0*c(16u)/3.0;if flag(64u){decay=2.0*(c(16u)*f32(n))/f32(n*stride);}off=0.5/C0;}
    g+=decay*(max(x-off,0.0)+min(x+off,0.0));}
   if !finite(r[2u*dim+j]){r[2u*dim+j]=0.0;}if !finite(r[3u*dim+j]){r[3u*dim+j]=0.0;}
   var color_step=f32(word(5u));
   if flag(8u){let source=(id*width+cell)/stride;color_step=f32(bitcast<i32>(input[source*words+4u*dim+1u]));}
   let color_bc=geometry_bias(color_step);
   let oldm=r[2u*dim+j];let oldv=r[3u*dim+j];let next=x+adam(j,g,lr,color_bc.x,color_bc.y);
   if finite(next){r[j]=next;}if !finite(r[2u*dim+j]){r[2u*dim+j]=oldm;}if !finite(r[3u*dim+j]){r[3u*dim+j]=oldv;}
  }
 }
 if flag(16u){for(var j=dim;j<2u*dim;j++){r[j]=0.0;}}
 }
 for(var j=0u;j<words;j++){output[base+j]=bitcast<u32>(r[j]);}
}
