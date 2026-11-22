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
const TILE_SIDE:u32=8u;
const WINDOW_SIDE:u32=2u*u32(HALO)+1u;
const TILE_STRIDE:u32=TILE_SIDE+2u*u32(HALO);
const TILE_PIXELS:u32=TILE_STRIDE*TILE_STRIDE;
const TILE_ROWS:u32=TILE_STRIDE*TILE_SIDE;
override BT_TILE_VECTORS:u32=1u;
var<workgroup> window_tile:array<vec4<f32>,BT_TILE_VECTORS>;

fn tile_origin(group:u32)->vec2<i32>{
 let tiles_x=(p.width-1u)/TILE_SIDE+1u;
 return vec2<i32>(vec2<u32>(group%tiles_x,group/tiles_x)*TILE_SIDE);
}
fn tile_coords(pixel:u32,stride:u32)->vec2<i32>{
 return vec2<i32>(i32(pixel%stride),i32(pixel/stride));
}
fn tile_centre(lane:u32)->i32{
 let local=tile_coords(lane,TILE_SIDE)+vec2<i32>(HALO);
 return local.y*i32(TILE_STRIDE)+local.x;
}
fn tile_offset(centre:i32,dx:i32,dy:i32)->u32{
 return u32(centre+dy*i32(TILE_STRIDE)+dx);
}

fn gauss(k:i32)->f32{
 if(k==0){return bitcast<f32>(0x3a86cab6u);}
 if(k==1){return bitcast<f32>(0x3bf8ff01u);}
 if(k==2){return bitcast<f32>(0x3d13758cu);}
 if(k==3){return bitcast<f32>(0x3ddff87fu);}
 if(k==4){return bitcast<f32>(0x3e5a1e1fu);}
 return bitcast<f32>(0x3e8832b0u);
}
fn kernel_weight(tap:u32)->f32{return gauss(HALO-abs(i32(tap)-HALO));}
fn vertical_sum(lane:u32,plane:u32)->vec4<f32>{
 let row=TILE_PIXELS+plane*TILE_ROWS+lane;
 var sum=window_tile[row]*gauss(0);
 for(var tap=1u;tap<WINDOW_SIDE;tap++){
  sum=fma(window_tile[row+tap*TILE_SIDE],vec4<f32>(kernel_weight(tap)),sum);
 }
 return sum;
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
fn tile_kept(cx:i32,cy:i32,centre:i32,dx:i32,dy:i32)->bool{
 if(BT_TILE_VECTORS>1u){return window_tile[tile_offset(centre,dx,dy)].w!=0.0;}
 return kept_at(cx+dx,cy+dy);
}
fn coverage_horiz(cx:i32,cy:i32,centre:i32,dy:i32)->f32{
 var acc=0.0;
 for(var d=1;d<=HALO;d++){
  let w=gauss(HALO-d);
  let ml=select(0.0,1.0,tile_kept(cx,cy,centre,-d,dy));
  let mr=select(0.0,1.0,tile_kept(cx,cy,centre,d,dy));
  acc=fma(w,ml+mr,acc);
 }
 acc=fma(gauss(HALO),select(0.0,1.0,tile_kept(cx,cy,centre,0,dy)),acc);
 return acc;
}
fn coverage(cx:i32,cy:i32,centre:i32)->f32{
 var acc=0.0;
 var first=0.0;
 for(var d=1;d<=HALO;d++){
  let w=gauss(HALO-d);
  let lo=cy-d;let hi=cy+d;
  let a=select(coverage_horiz(cx,cy,centre,-d),GAUSS_SUM,lo<0 || lo>=i32(p.height));
  let c=select(coverage_horiz(cx,cy,centre,d),GAUSS_SUM,hi<0 || hi>=i32(p.height));
  if(d==1){first=a+c;}else if(d==2){acc=fma(gauss(4),first,w*(a+c));}else{acc=fma(w,a+c,acc);}
 }
 acc=fma(gauss(HALO),coverage_horiz(cx,cy,centre,0),acc);
 return acc;
}

fn moment_sample(xy:vec2<i32>,channel:u32)->vec4<f32>{
 if(!in_img(xy.x,xy.y)){return vec4<f32>(0.0,0.0,0.0,1.0);}
 if(!kept_at(xy.x,xy.y)){return vec4<f32>(0.0);}
 let offset=PW*idx(xy.x,xy.y)+channel;
 return vec4<f32>(sf(offset),sf(offset+3u),sf(offset+8u),1.0);
}
fn moment_terms(sample:vec4<f32>)->array<vec4<f32>,2>{
 let x=sample.x;let y=sample.y;let b=sample.z;
 return array<vec4<f32>,2>(vec4<f32>(x,x*x,y,y*y),vec4<f32>(x*y,b,b*b,b*y));
}
fn moment_row(start:vec2<i32>,tile_start:u32,channel:u32)->array<vec4<f32>,2>{
 var sample:vec4<f32>;
 if(BT_TILE_VECTORS>1u){
  sample=window_tile[tile_start];
 }else{
  sample=moment_sample(start,channel);
 }
 let first=moment_terms(sample);
 var low=first[0]*gauss(0);var high=first[1]*gauss(0);
 for(var tap=1u;tap<WINDOW_SIDE;tap++){
  if(BT_TILE_VECTORS>1u){
   sample=window_tile[tile_start+tap];
  }else{
   sample=moment_sample(start+vec2<i32>(i32(tap),0),channel);
  }
  let terms=moment_terms(sample);
  let w=vec4<f32>(kernel_weight(tap));
  low=fma(terms[0],w,low);
  high=fma(terms[1],w,high);
 }
 return array<vec4<f32>,2>(low,high);
}
fn linear_moments(xy:vec2<i32>,channel:u32)->array<vec4<f32>,2>{
 let start=xy-vec2<i32>(HALO);
 let first=moment_row(start,0u,channel);
 var low=first[0]*gauss(0);var high=first[1]*gauss(0);
 for(var tap=1u;tap<WINDOW_SIDE;tap++){
  let row=moment_row(start+vec2<i32>(0,i32(tap)),0u,channel);
  let w=vec4<f32>(kernel_weight(tap));
  low=fma(row[0],w,low);
  high=fma(row[1],w,high);
 }
 return array<vec4<f32>,2>(low,high);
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
 let base=PW*i;
 dst[base+8u]=bitcast<u32>(acc.x*inv);
 dst[base+9u]=bitcast<u32>(acc.y*inv);
 dst[base+10u]=bitcast<u32>(acc.z*inv);
 dst[base+11u]=bitcast<u32>(nrm);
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
fn moments(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let origin=tile_origin(group.x);
 let xy=select(tile_coords(id.x,p.width),origin+tile_coords(lane,TILE_SIDE),BT_TILE_VECTORS>1u);
 let valid=in_img(xy.x,xy.y);
 let centre=tile_centre(lane);
 let i=select(0u,idx(xy.x,xy.y),valid);
 let base=i*SW;
 let cx=xy.x;let cy=xy.y;
 let need_cov=p.has_mask!=0u || p.sat>0.0;
 var centre_keep=false;
 var inv_cov=1.0;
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
  var sums:array<vec4<f32>,2>;
  if(BT_TILE_VECTORS>1u){
   for(var pixel=lane;pixel<TILE_PIXELS;pixel+=64u){
    let coord=origin+tile_coords(pixel,TILE_STRIDE)-vec2<i32>(HALO);
    window_tile[pixel]=moment_sample(coord,c);
   }
   workgroupBarrier();
   for(var row=lane;row<TILE_ROWS;row+=64u){
    let start=(row/TILE_SIDE)*TILE_STRIDE+row%TILE_SIDE;
    let horizontal=moment_row(vec2<i32>(0),start,c);
    window_tile[TILE_PIXELS+row]=horizontal[0];
    window_tile[TILE_PIXELS+TILE_ROWS+row]=horizontal[1];
   }
   workgroupBarrier();
   sums=array<vec4<f32>,2>(vertical_sum(lane,0u),vertical_sum(lane,1u));
   if(c==0u && valid){
    centre_keep=tile_kept(cx,cy,centre,0,0);
    if(need_cov){inv_cov=1.0/max(coverage(cx,cy,centre),1e-6);}
   }
   workgroupBarrier();
  }else{
   if(valid){
    sums=linear_moments(xy,c);
    if(c==0u){
     centre_keep=kept_at(cx,cy);
     if(need_cov){inv_cov=1.0/max(coverage(cx,cy,centre),1e-6);}
    }
   }
  }
  let gw=select(0.0,(-p.loss_w)/(3.0*f32(p.width)*f32(p.height))*inv_cov,centre_keep);
  let sx=sums[0].x;let sx2=sums[0].y;let sy=sums[0].z;let sy2=sums[0].w;
  let sxy=sums[1].x;let sb=sums[1].y;let sb2=sums[1].z;let sby=sums[1].w;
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
 if(!valid){return;}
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
fn scratch_deriv(x:i32,y:i32,off:u32)->vec3<f32>{
 if(!in_img(x,y)){return vec3<f32>(0.0);}
 let i=idx(x,y);
 return vec3<f32>(scratch_f(i,off),scratch_f(i,off+3u),scratch_f(i,off+6u));
}
fn gather_pixel(i:u32,origin:vec2<i32>,lane:u32)->u32{
 if(BT_TILE_VECTORS>1u){
  let xy=origin+tile_coords(lane,TILE_SIDE);
  if(!in_img(xy.x,xy.y)){return p.count;}
  return idx(xy.x,xy.y);
 }
 return i;
}
fn sum_derivatives(i:u32,origin:vec2<i32>,lane:u32,off:u32,keep:bool)->vec3<f32>{
 if(BT_TILE_VECTORS>1u){
  for(var pixel=lane;pixel<TILE_PIXELS;pixel+=64u){
   let xy=origin+tile_coords(pixel,TILE_STRIDE)-vec2<i32>(HALO);
   window_tile[pixel]=vec4<f32>(scratch_deriv(xy.x,xy.y,off),0.0);
  }
  workgroupBarrier();
  for(var row=lane;row<TILE_ROWS;row+=64u){
   let start=(row/TILE_SIDE)*TILE_STRIDE+row%TILE_SIDE;
   var sum=window_tile[start]*gauss(0);
   for(var tap=1u;tap<WINDOW_SIDE;tap++){
    sum=fma(window_tile[start+tap],vec4<f32>(kernel_weight(tap)),sum);
   }
   window_tile[TILE_PIXELS+row]=sum;
  }
  workgroupBarrier();
  let result=vertical_sum(lane,0u).xyz;
  workgroupBarrier();
  return result;
 }
 if(!keep){return vec3<f32>(0.0);}
 let px=i32(i%p.width);let py=i32(i/p.width);
 var sums=vec3<f32>(0.0);
 for(var dy=-HALO;dy<=HALO;dy++){
  for(var dx=-HALO;dx<=HALO;dx++){
   let ww=gauss(HALO-abs(dx))*gauss(HALO-abs(dy));
   sums+=ww*scratch_deriv(px-dx,py-dy,off);
  }
 }
 return sums;
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let origin=tile_origin(group.x);
 let i=gather_pixel(id.x,origin,lane);
 var g=vec3<f32>(0.0);
 let pixel_kept=i<p.count && src[i*SW+3u]!=0u;
 for(var c=0u;c<3u;c++){
  let sums=sum_derivatives(i,origin,lane,4u+c,pixel_kept);
  if(pixel_kept){
   let p1v=scratch_f(i,22u+c);let p2v=scratch_f(i,25u+c);
   g[c]=sums.x+(2.0*p1v)*sums.y+p2v*sums.z;
  }
 }
 if(i>=p.count){return;}
 let o=i*7u;
 dst[o]=src[i*SW];dst[o+1u]=src[i*SW+1u];dst[o+2u]=src[i*SW+2u];
 dst[o+3u]=bitcast<u32>(g.x);dst[o+4u]=bitcast<u32>(g.y);dst[o+5u]=bitcast<u32>(g.z);
 // Reuse the saved full SSIM scalar; do not overwrite the blur normalizer.
 dst[o+6u]=bitcast<u32>(p.map_w*(1.0-scratch_f(i,0u)));
}

@compute @workgroup_size(64)
fn gather_blur(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let origin=tile_origin(group.x);
 let i=gather_pixel(id.x,origin,lane);
 var gb=vec3<f32>(0.0);
 let pixel_kept=i<p.count && src[i*SW+3u]!=0u;
 for(var c=0u;c<3u;c++){
  let sums=sum_derivatives(i,origin,lane,13u+c,pixel_kept);
  if(pixel_kept){
   let p2v=scratch_f(i,25u+c);let bv=scratch_f(i,28u+c);let nrm=scratch_f(i,31u);
   gb[c]=select(0.0,(sums.x+(2.0*bv)*sums.y+p2v*sums.z)/nrm,nrm>0.0);
  }
 }
 if(i>=p.count){return;}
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
