// spirula-shader: native-ssim-bt version: 1
// Blur-tolerant one-scale SSIM multipass (ssim_bt_blur / ssim_bt_bwd /
// ssim_bt_blur_adj). Three-buffer ABI; O(N·window). Extended uniform carries
// radius + Gaussian taps. Packed input: 12 u32/pixel; scratch: 32 u32/pixel.
// Scratch slot31 is the blur norm, live through gather_blur; full map derives
// from saved SSIM slot0. Contractions reproduce the pinned Metal arithmetic.
struct Params {
  count:u32, width:u32, height:u32, radius:u32,
  tap0:f32, tap1:f32, tap2:f32, tap3:f32,
  tap4:f32, tap5:f32, tap6:f32, map_mode:u32,
  loss_w:f32, map_w:f32, sat:f32, has_mask:u32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
const HALO:i32=5;
const C1:f32=0.0001;
const C2:f32=0.0009;
const GAUSS_SUM:f32=0.9999999;
const BT_TEMP:f32=50.0;
const BT_LN2:f32=0.69314718;
const PW:u32=12u;
const SW:u32=32u;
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
fn tap(d:u32)->f32{
 if(d==0u){return p.tap0;} if(d==1u){return p.tap1;} if(d==2u){return p.tap2;}
 if(d==3u){return p.tap3;} if(d==4u){return p.tap4;} if(d==5u){return p.tap5;}
 return p.tap6;
}
fn kept_at(x:i32,y:i32)->bool{
 if(!in_img(x,y)){return true;}
 let s=PW*idx(x,y);
 if(p.has_mask!=0u && src[s+6u]==0u){return false;}
 if(p.sat>0.0){
  let a=vec3<f32>(sf(s),sf(s+1u),sf(s+2u));let b=vec3<f32>(sf(s+3u),sf(s+4u),sf(s+5u));
  if(all(a>vec3<f32>(p.sat))&&all(b>vec3<f32>(p.sat))){return false;}
 }
 return true;
}
fn pix_at(which:u32,x:i32,y:i32,c:u32)->f32{
 if(!in_img(x,y)){return 0.0;}
 return sf(PW*idx(x,y)+which*3u+c);
}
fn blur_at(x:i32,y:i32,c:u32)->f32{
 if(!in_img(x,y)){return 0.0;}
 return sf(PW*idx(x,y)+8u+c);
}
fn coverage_horiz(cx:i32,yy:i32)->f32{
 var acc=0.0;
 var first=0.0;
 for(var d=1;d<=HALO;d++){
  let w=gauss(HALO-d);
  let ml=select(0.0,1.0,kept_at(cx-d,yy));
  let mr=select(0.0,1.0,kept_at(cx+d,yy));
  acc=fma(w,ml+mr,acc);
 }
 acc=fma(gauss(HALO),select(0.0,1.0,kept_at(cx,yy)),acc);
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

@compute @workgroup_size(64)
fn blur_h(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let r=i32(p.radius);let cx=i32(i%p.width);let cy=i32(i/p.width);
 var acc=vec4<f32>(0.0);
 for(var d=-r;d<=r;d++){
  let xx=cx+d;if(xx<0 || xx>=i32(p.width)){continue;}
  if(!kept_at(xx,cy)){continue;}
  let s=PW*idx(xx,cy);let wt=tap(u32(abs(d)));
  acc=fma(vec4<f32>(wt),vec4<f32>(sf(s),sf(s+1u),sf(s+2u),1.0),acc);
 }
 let o=i*4u;
 dst[o]=bitcast<u32>(acc.x);dst[o+1u]=bitcast<u32>(acc.y);
 dst[o+2u]=bitcast<u32>(acc.z);dst[o+3u]=bitcast<u32>(acc.w);
}

@compute @workgroup_size(64)
fn blur_v(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let r=i32(p.radius);let cx=i32(i%p.width);let cy=i32(i/p.width);
 var acc=vec4<f32>(0.0);
 for(var d=-r;d<=r;d++){
  let yy=cy+d;if(yy<0 || yy>=i32(p.height)){continue;}
  let s=idx(cx,yy)*4u;let wt=tap(u32(abs(d)));
  acc=fma(vec4<f32>(wt),vec4<f32>(sf(s),sf(s+1u),sf(s+2u),sf(s+3u)),acc);
 }
 // One Newton residual restores the correctly-rounded native reciprocal.
 // WGSL division alone can differ by 1 ULP and amplify structure-map error.
 let nrm=acc.w;let recip=1.0/nrm;let inv=select(0.0,fma(recip,fma(-nrm,recip,1.0),recip),nrm>0.0);
 let o=i*4u;
 dst[o]=bitcast<u32>(acc.x*inv);dst[o+1u]=bitcast<u32>(acc.y*inv);
 dst[o+2u]=bitcast<u32>(acc.z*inv);dst[o+3u]=bitcast<u32>(nrm);
}

@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let s=i*4u;let base=PW*i;
 dst[base+8u]=src[s];dst[base+9u]=src[s+1u];
 dst[base+10u]=src[s+2u];dst[base+11u]=src[s+3u];
}

fn soft_max(s0:f32,s1:f32)->vec3<f32>{
 let top=max(s0,s1);
 let e0=exp(BT_TEMP*(s0-top));let e1=exp(BT_TEMP*(s1-top));
 let w0=e0/(e0+e1);
 return vec3<f32>(top+(log(e0+e1)-BT_LN2)/BT_TEMP,w0,1.0-w0);
}
fn ssim_deriv(mu1:f32,mu2:f32,s11:f32,s22:f32,s12:f32)->vec4<f32>{
 let A=mu1*mu1+mu2*mu2+C1;let B=s11+s22+C2;let Cc=2.0*mu1*mu2+C1;let D=2.0*s12+C2;
 let a_mu=(mu2*2.0*D)/(A*B)-(mu2*2.0*Cc)/(A*B)-(mu1*2.0*Cc*D)/(A*A*B)+(mu1*2.0*Cc*D)/(A*B*B);
 return vec4<f32>((Cc*D)/(A*B),a_mu,(-Cc*D)/(A*B*B),(2.0*Cc)/(A*B));
}

@compute @workgroup_size(64)
fn moments(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let base=i*SW;
 for(var j=0u;j<SW;j++){dst[base+j]=0u;}
 let cx=i32(i%p.width);let cy=i32(i/p.width);
 let need_cov=p.has_mask!=0u || p.sat>0.0;
 let centre_keep=kept_at(cx,cy);
 let inv_cov=select(1.0,1.0/max(coverage(cx,cy),1e-6),need_cov);
 let gw=select(0.0,(-p.loss_w)/(3.0*f32(p.width)*f32(p.height))*inv_cov,centre_keep);
 var ssim_acc=0.0;
 var map_acc=0.0;
 var dmu0=vec3<f32>(0.0);var ds10=vec3<f32>(0.0);var ds120=vec3<f32>(0.0);
 var dmu1=vec3<f32>(0.0);var ds11=vec3<f32>(0.0);var ds121=vec3<f32>(0.0);
 let s0=PW*i;
 let p1=vec3<f32>(sf(s0),sf(s0+1u),sf(s0+2u));
 let p2=vec3<f32>(sf(s0+3u),sf(s0+4u),sf(s0+5u));
 let bv=vec3<f32>(sf(s0+8u),sf(s0+9u),sf(s0+10u));
 let nrm=sf(s0+11u);
 for(var c=0u;c<3u;c++){
  var sx=0.0;var sx2=0.0;var sy=0.0;var sy2=0.0;var sxy=0.0;
  var sb=0.0;var sb2=0.0;var sby=0.0;
  var sums=array<f32,8>(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);
  var first_y=array<f32,8>(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);
  for(var dy=-HALO;dy<=HALO;dy++){
   var row=array<f32,8>(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);
   var first_x=array<f32,8>(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);
   for(var dx=-HALO;dx<=HALO;dx++){
    let wx=gauss(HALO-abs(dx));let xx=cx+dx;let yy=cy+dy;let keep=kept_at(xx,yy);
    let x=select(0.0,pix_at(0u,xx,yy,c),keep);let y=select(0.0,pix_at(1u,xx,yy,c),keep);let b=select(0.0,blur_at(xx,yy,c),keep);
    let terms=array<f32,8>(x,x*x,y,y*y,x*y,b,b*b,b*y);
    for(var j=0u;j<8u;j++){
     if(dx == -HALO){first_x[j]=terms[j];}
     else if(dx == -HALO+1){row[j]=fma(terms[j],wx,first_x[j]*gauss(0));}
     else{row[j]=fma(terms[j],wx,row[j]);}
    }
   }
   let wy=gauss(HALO-abs(dy));
   for(var j=0u;j<8u;j++){
    if(dy == -HALO){first_y[j]=row[j];}
    else if(dy == -HALO+1){sums[j]=fma(row[j],wy,first_y[j]*gauss(0));}
    else{sums[j]=fma(row[j],wy,sums[j]);}
   }
  }
  sx=sums[0];sx2=sums[1];sy=sums[2];sy2=sums[3];sxy=sums[4];sb=sums[5];sb2=sums[6];sby=sums[7];
  let mx=sx*inv_cov;let my=sy*inv_cov;
  let sxx=fma(sx2,inv_cov,-(mx*mx));let syy=fma(sy2,inv_cov,-(my*my));let sxyv=fma(sxy,inv_cov,-(mx*my));
  let mb=sb*inv_cov;let sbb=fma(sb2,inv_cov,-(mb*mb));let sbyv=fma(sby,inv_cov,-(mb*my));
  let d0=ssim_deriv(mx,my,sxx,syy,sxyv);
  let d1=ssim_deriv(mb,my,sbb,syy,sbyv);
  let sm=soft_max(d0.x,d1.x);
  let cs0=(2.0*sxyv+C2)/(sxx+syy+C2);
  let cs1=(2.0*sbyv+C2)/(sbb+syy+C2);
  let cs=sm.y*cs0+sm.z*cs1;
  let vy=max(syy,0.0);
  let str0=(2.0*sxyv+C2)/(2.0*sqrt(max(sxx,0.0)*vy)+C2);
  let str1=(2.0*sbyv+C2)/(2.0*sqrt(max(sbb,0.0)*vy)+C2);
  let structure=sm.y*str0+sm.z*str1;
  var lm=sm.x;
  if(p.map_mode==0u){lm=1.0;}
  else if(p.map_mode==2u){lm=cs;}
  else if(p.map_mode==3u){lm=structure;}
  ssim_acc+=select(1.0,sm.x,centre_keep);
  map_acc+=select(1.0,lm,centre_keep);
  dmu0[c]=d0.y*sm.y*gw;ds10[c]=d0.z*sm.y*gw;ds120[c]=d0.w*sm.y*gw;
  dmu1[c]=d1.y*sm.z*gw;ds11[c]=d1.z*sm.z*gw;ds121[c]=d1.w*sm.z*gw;
 }
 let ssim=ssim_acc/3.0;
 let map_lm=map_acc/3.0;
 dst[base]=bitcast<u32>(ssim);
 dst[base+1u]=bitcast<u32>(p.map_w*(1.0-map_lm));
 dst[base+2u]=select(0u,1u,centre_keep);
 dst[base+3u]=select(0u,1u,centre_keep);
 dst[base+4u]=bitcast<u32>(dmu0.x);dst[base+5u]=bitcast<u32>(dmu0.y);dst[base+6u]=bitcast<u32>(dmu0.z);
 dst[base+7u]=bitcast<u32>(ds10.x);dst[base+8u]=bitcast<u32>(ds10.y);dst[base+9u]=bitcast<u32>(ds10.z);
 dst[base+10u]=bitcast<u32>(ds120.x);dst[base+11u]=bitcast<u32>(ds120.y);dst[base+12u]=bitcast<u32>(ds120.z);
 dst[base+13u]=bitcast<u32>(dmu1.x);dst[base+14u]=bitcast<u32>(dmu1.y);dst[base+15u]=bitcast<u32>(dmu1.z);
 dst[base+16u]=bitcast<u32>(ds11.x);dst[base+17u]=bitcast<u32>(ds11.y);dst[base+18u]=bitcast<u32>(ds11.z);
 dst[base+19u]=bitcast<u32>(ds121.x);dst[base+20u]=bitcast<u32>(ds121.y);dst[base+21u]=bitcast<u32>(ds121.z);
 dst[base+22u]=bitcast<u32>(p1.x);dst[base+23u]=bitcast<u32>(p1.y);dst[base+24u]=bitcast<u32>(p1.z);
 dst[base+25u]=bitcast<u32>(p2.x);dst[base+26u]=bitcast<u32>(p2.y);dst[base+27u]=bitcast<u32>(p2.z);
 dst[base+28u]=bitcast<u32>(bv.x);dst[base+29u]=bitcast<u32>(bv.y);dst[base+30u]=bitcast<u32>(bv.z);
 // Slot 31 remains live until gather_blur has divided by blur normalization.
 dst[base+31u]=bitcast<u32>(nrm);
}

fn scratch_f(i:u32, off:u32)->f32{return bitcast<f32>(src[i*SW+off]);}
fn scratch_deriv(x:i32,y:i32,off:u32)->f32{
 if(!in_img(x,y)){return 0.0;}
 return scratch_f(idx(x,y),off);
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let o=i*7u;let px=i32(i%p.width);let py=i32(i/p.width);
 dst[o]=src[i*SW];dst[o+1u]=src[i*SW+1u];dst[o+2u]=src[i*SW+2u];
 var g=vec3<f32>(0.0);
 let pixel_kept=src[i*SW+3u]!=0u;
 if(pixel_kept){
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
   let p1v=scratch_f(i,22u+c);let p2v=scratch_f(i,25u+c);
   g[c]=sum0+(2.0*p1v)*sum1+p2v*sum2;
  }
 }
 dst[o+3u]=bitcast<u32>(g.x);dst[o+4u]=bitcast<u32>(g.y);dst[o+5u]=bitcast<u32>(g.z);
 // Reuse the saved full SSIM scalar; do not overwrite the blur normalizer.
 dst[o+6u]=bitcast<u32>(p.map_w*(1.0-scratch_f(i,0u)));
}

@compute @workgroup_size(64)
fn gather_blur(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if i>=p.count{return;}
 let px=i32(i%p.width);let py=i32(i/p.width);
 var gb=vec3<f32>(0.0);
 let pixel_kept=src[i*SW+3u]!=0u;
 if(pixel_kept){
  for(var c=0u;c<3u;c++){
   var b0=0.0;var b1=0.0;var b2=0.0;
   for(var dy=-HALO;dy<=HALO;dy++){
    for(var dx=-HALO;dx<=HALO;dx++){
     let ww=gauss(HALO-abs(dx))*gauss(HALO-abs(dy));
     let cx=px-dx;let cy=py-dy;
     b0+=ww*scratch_deriv(cx,cy,13u+c);
     b1+=ww*scratch_deriv(cx,cy,16u+c);
     b2+=ww*scratch_deriv(cx,cy,19u+c);
    }
   }
   let p2v=scratch_f(i,25u+c);let bv=scratch_f(i,28u+c);let nrm=scratch_f(i,31u);
   gb[c]=select(0.0,(b0+(2.0*bv)*b1+p2v*b2)/nrm,nrm>0.0);
  }
 }
 let o=i*4u;
 dst[o]=bitcast<u32>(gb.x);dst[o+1u]=bitcast<u32>(gb.y);
 dst[o+2u]=bitcast<u32>(gb.z);dst[o+3u]=select(0u,1u,pixel_kept);
}

@compute @workgroup_size(64)
fn blur_adj_h(@builtin(global_invocation_id) id:vec3<u32>){
 // Separable B^T horizontal. Radius/taps come from uniform Params (not src).
 // g_blur.w carries the actual pixel keep bit from gather_blur (mask/sat).
 let i=id.x;if i>=p.count{return;}
 let r=i32(p.radius);let cx=i32(i%p.width);let cy=i32(i/p.width);
 var acc=vec3<f32>(0.0);
 let keep=src[i*4u+3u];
 for(var d=-r;d<=r;d++){
  let xx=cx+d;if(xx<0 || xx>=i32(p.width)){continue;}
  let s=idx(xx,cy)*4u;let wt=tap(u32(abs(d)));
  acc+=wt*vec3<f32>(sf(s),sf(s+1u),sf(s+2u));
 }
 let o=i*4u;
 dst[o]=bitcast<u32>(acc.x);dst[o+1u]=bitcast<u32>(acc.y);
 dst[o+2u]=bitcast<u32>(acc.z);dst[o+3u]=keep;
}

@compute @workgroup_size(64)
fn blur_adj_v(@builtin(global_invocation_id) id:vec3<u32>){
 // Separable B^T vertical into sharp grads. Apply only when this pixel was kept
 // (original _bt_mask at the adjoint output), matching gather_blur's keep bit.
 let i=id.x;if i>=p.count{return;}
 let r=i32(p.radius);let cx=i32(i%p.width);let cy=i32(i/p.width);
 var acc=vec3<f32>(0.0);
 let keep=src[i*4u+3u];
 for(var d=-r;d<=r;d++){
  let yy=cy+d;if(yy<0 || yy>=i32(p.height)){continue;}
  let s=idx(cx,yy)*4u;let wt=tap(u32(abs(d)));
  acc+=wt*vec3<f32>(sf(s),sf(s+1u),sf(s+2u));
 }
 let o=i*7u;
 if(keep==0u){return;}
 dst[o+3u]=bitcast<u32>(bitcast<f32>(dst[o+3u])+acc.x);
 dst[o+4u]=bitcast<u32>(bitcast<f32>(dst[o+4u])+acc.y);
 dst[o+5u]=bitcast<u32>(bitcast<f32>(dst[o+5u])+acc.z);
}
