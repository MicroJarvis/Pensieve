// spirula-shader: native-ssim version: 1
// Pass A `moments`: separable horiz/vert pair order (fused_ssim.slang:243-294).
// Pass B `gather`: reverse Gaussian (fixture VJP; flat 121 associative form).
// Scratch 20 f32: ssim,mode_map,valid,pixel_kept, dmu[3],ds1[3],ds12[3], p1[3],p2[3],full_map.
struct Params { count:u32, width:u32, height:u32, map_mode:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
const HALO:i32=5;
const C1:f32=0.0001;
const C2:f32=0.0009;
const GAUSS_SUM:f32=0.9999999;
const SW:u32=20u;
fn gauss(k:i32)->f32{
 if(k==0){return bitcast<f32>(0x3a86cab6u);}
 if(k==1){return bitcast<f32>(0x3bf8ff01u);}
 if(k==2){return bitcast<f32>(0x3d13758cu);}
 if(k==3){return bitcast<f32>(0x3ddff87fu);}
 if(k==4){return bitcast<f32>(0x3e5a1e1fu);}
 return bitcast<f32>(0x3e8832b0u);
}
fn sf(i:u32)->f32{return bitcast<f32>(src[i]);}
fn in_img(x:i32,y:i32)->bool{return x>=0 && y>=0 && x<i32(p.width) && y<i32(p.height);}
fn idx(x:i32,y:i32)->u32{return u32(y)*p.width+u32(x);}
fn kept_color(x:i32,y:i32)->bool{
 if(!in_img(x,y)){return true;}
 let i=idx(x,y);let s=16u+8u*i;
 if(src[7u]!=0u && src[s+6u]==0u){return false;}
 let sat=sf(6u);if(sat>0.0){
  let a=vec3<f32>(sf(s),sf(s+1u),sf(s+2u));let b=vec3<f32>(sf(s+3u),sf(s+4u),sf(s+5u));
  if(all(a>vec3<f32>(sat))&&all(b>vec3<f32>(sat))){return false;}
 }
 return true;
}
fn pix(which:u32,x:i32,y:i32,c:u32)->f32{
 if(!in_img(x,y)){return 0.0;}
 let s=16u+8u*idx(x,y);return sf(s+which*3u+c);
}
fn coverage_horiz(cx:i32,yy:i32)->f32{
 var acc=0.0;
 var first=0.0;
 for(var d=1;d<=HALO;d++){
  let w=gauss(HALO-d);
  let ml=select(0.0,1.0,kept_color(cx-d,yy));
  let mr=select(0.0,1.0,kept_color(cx+d,yy));
  acc=fma(w,ml+mr,acc);
 }
 acc=fma(gauss(HALO),select(0.0,1.0,kept_color(cx,yy)),acc);
 return acc;
}
fn coverage(cx:i32,cy:i32)->f32{
 var acc=0.0;
 var first=0.0;
 for(var d=1;d<=HALO;d++){
  let w=gauss(HALO-d);
  let lo=cy-d;let hi=cy+d;
  let a=select(coverage_horiz(cx,lo),GAUSS_SUM,lo<0 || lo>=i32(p.height));
  let c=select(coverage_horiz(cx,hi),GAUSS_SUM,hi<0 || hi>=i32(p.height));
  if(d==1){first=a+c;}else if(d==2){acc=fma(gauss(4),first,w*(a+c));}else{acc=fma(w,a+c,acc);}
 }
 acc=fma(gauss(HALO),coverage_horiz(cx,cy),acc);
 return acc;
}
// Pinned horizontal pair sums with explicit native Metal contractions.
fn moment_horiz_row(cx:i32,yy:i32,c:u32)->array<f32,5>{
 var out=array<f32,5>(0.0,0.0,0.0,0.0,0.0);
 var first=array<f32,5>(0.0,0.0,0.0,0.0,0.0);
 for(var d=1;d<=HALO;d++){
  let w=gauss(HALO-d);
  let keep_l=kept_color(cx-d,yy);let keep_r=kept_color(cx+d,yy);
  let xl=select(0.0,pix(0u,cx-d,yy,c),keep_l);
  let xr=select(0.0,pix(0u,cx+d,yy,c),keep_r);
  let yl=select(0.0,pix(1u,cx-d,yy,c),keep_l);
  let yr=select(0.0,pix(1u,cx+d,yy,c),keep_r);
  let terms=array<f32,5>(xl+xr,fma(xl,xl,xr*xr),yl+yr,fma(yl,yl,yr*yr),fma(xl,yl,xr*yr));
  for(var j=0u;j<5u;j++){
   if(d==1){first[j]=terms[j];}else if(d==2){out[j]=fma(gauss(4),first[j],terms[j]*w);}else{out[j]=fma(terms[j],w,out[j]);}
  }
 }
 let keep_c=kept_color(cx,yy);
 let xx=select(0.0,pix(0u,cx,yy,c),keep_c);
 let yyv=select(0.0,pix(1u,cx,yy,c),keep_c);
 let wc=gauss(HALO);
 let terms=array<f32,5>(xx,xx*xx,yyv,yyv*yyv,xx*yyv);
 for(var j=0u;j<5u;j++){out[j]=fma(terms[j],wc,out[j]);}
 return out;
}

@compute @workgroup_size(64)
fn moments(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let base=i*SW;
 for(var j=0u;j<SW;j++){dst[base+j]=0u;}
 let cx=i32(i%p.width);let cy=i32(i/p.width);
 let loss_w=sf(0u);let map_w=sf(1u);
 let need_cov=src[7u]!=0u || sf(6u)>0.0;
 let centre_keep=kept_color(cx,cy);
 let pixel_kept=kept_color(cx,cy);
 let inv_cov=select(1.0,1.0/max(coverage(cx,cy),1e-6),need_cov);
 let grad_scale=(-loss_w)/(3.0*f32(p.width)*f32(p.height));
 let masked=select(0.0,grad_scale,centre_keep);
 var ssim_acc=0.0;
 var map_acc=0.0;
 var dmu=vec3<f32>(0.0);var ds1=vec3<f32>(0.0);var ds12=vec3<f32>(0.0);
 let s0=16u+8u*i;
 let p1=vec3<f32>(sf(s0),sf(s0+1u),sf(s0+2u));
 let p2=vec3<f32>(sf(s0+3u),sf(s0+4u),sf(s0+5u));
 for(var c=0u;c<3u;c++){
  var sx=0.0;var sx2=0.0;var sy=0.0;var sy2=0.0;var sxy=0.0;
  var sums=array<f32,5>(0.0,0.0,0.0,0.0,0.0);
  var first=array<f32,5>(0.0,0.0,0.0,0.0,0.0);
  for(var d=1;d<=HALO;d++){
   let w=gauss(HALO-d);let lo=moment_horiz_row(cx,cy-d,c);let hi=moment_horiz_row(cx,cy+d,c);
   for(var j=0u;j<5u;j++){
    let term=lo[j]+hi[j];
    if(d==1){first[j]=term;}else if(d==2){sums[j]=fma(gauss(4),first[j],term*w);}else{sums[j]=fma(term,w,sums[j]);}
   }
  }
  let ctr=moment_horiz_row(cx,cy,c);let wc=gauss(HALO);
  for(var j=0u;j<5u;j++){sums[j]=fma(ctr[j],wc,sums[j]);}
  sx=sums[0];sx2=sums[1];sy=sums[2];sy2=sums[3];sxy=sums[4];
  let mu1=sx*inv_cov;let mu2=sy*inv_cov;
  let s1=sx2*inv_cov-mu1*mu1;let s2=sy2*inv_cov-mu2*mu2;let s12v=sxy*inv_cov-mu1*mu2;
  let A=mu1*mu1+mu2*mu2+C1;let B=s1+s2+C2;let Cc=2.0*mu1*mu2+C1;let D=2.0*s12v+C2;
  let ssim_v=(Cc*D)/(A*B);
  let cs=D/B;
  let s1s2=sqrt(max(s1,0.0)*max(s2,0.0));
  let structure=D/(2.0*s1s2+C2);
  var lm=ssim_v;
  if(p.map_mode==0u){lm=1.0;}
  else if(p.map_mode==2u){lm=cs;}
  else if(p.map_mode==3u){lm=structure;}
  ssim_acc+=select(1.0,ssim_v,centre_keep);
  map_acc+=select(1.0,lm,centre_keep);
  dmu[c]=((mu2*2.0*D)/(A*B)-(mu2*2.0*Cc)/(A*B)-(mu1*2.0*Cc*D)/(A*A*B)+(mu1*2.0*Cc*D)/(A*B*B))*masked*inv_cov;
  ds1[c]=((-Cc*D)/(A*B*B))*masked*inv_cov;
  ds12[c]=((2.0*Cc)/(A*B))*masked*inv_cov;
 }
 let ssim=ssim_acc/3.0;
 let map_lm=map_acc/3.0;
 dst[base]=bitcast<u32>(ssim);
 dst[base+1u]=bitcast<u32>(map_w*(1.0-map_lm));
 dst[base+2u]=select(0u,1u,centre_keep);
 dst[base+3u]=select(0u,1u,pixel_kept);
 dst[base+4u]=bitcast<u32>(dmu.x);dst[base+5u]=bitcast<u32>(dmu.y);dst[base+6u]=bitcast<u32>(dmu.z);
 dst[base+7u]=bitcast<u32>(ds1.x);dst[base+8u]=bitcast<u32>(ds1.y);dst[base+9u]=bitcast<u32>(ds1.z);
 dst[base+10u]=bitcast<u32>(ds12.x);dst[base+11u]=bitcast<u32>(ds12.y);dst[base+12u]=bitcast<u32>(ds12.z);
 dst[base+13u]=bitcast<u32>(p1.x);dst[base+14u]=bitcast<u32>(p1.y);dst[base+15u]=bitcast<u32>(p1.z);
 dst[base+16u]=bitcast<u32>(p2.x);dst[base+17u]=bitcast<u32>(p2.y);dst[base+18u]=bitcast<u32>(p2.z);
 dst[base+19u]=bitcast<u32>(map_w*(1.0-ssim));
}

fn scratch_f(i:u32, off:u32)->f32{return bitcast<f32>(src[i*SW+off]);}
fn scratch_deriv(x:i32,y:i32,off:u32)->f32{
 if(!in_img(x,y)){return 0.0;}
 return scratch_f(idx(x,y),off);
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let o=i*7u;
 let px=i32(i%p.width);let py=i32(i/p.width);
 dst[o]=src[i*SW];dst[o+1u]=src[i*SW+1u];dst[o+2u]=src[i*SW+2u];
 var g=vec3<f32>(0.0);
 if(src[i*SW+3u]!=0u){
  for(var c=0u;c<3u;c++){
   var sum0=0.0;var sum1=0.0;var sum2=0.0;
   for(var dy=-HALO;dy<=HALO;dy++){
    for(var dx=-HALO;dx<=HALO;dx++){
     let ww=gauss(HALO-abs(dx))*gauss(HALO-abs(dy));
     let cx=px-dx;let cy=py-dy;
     sum0+=ww*scratch_deriv(cx,cy,4u+c);
     sum1+=ww*scratch_deriv(cx,cy,7u+c);
     sum2+=ww*scratch_deriv(cx,cy,10u+c);
    }
   }
   let p1v=scratch_f(i,13u+c);let p2v=scratch_f(i,16u+c);
   g[c]=sum0+(2.0*p1v)*sum1+p2v*sum2;
  }
 }
 dst[o+3u]=bitcast<u32>(g.x);dst[o+4u]=bitcast<u32>(g.y);dst[o+5u]=bitcast<u32>(g.z);
 dst[o+6u]=src[i*SW+19u];
}
