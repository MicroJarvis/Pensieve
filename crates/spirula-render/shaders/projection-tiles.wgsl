// spirula-shader: projection-tiles version: 4
// Three-buffer ABI v2. Every projected source occupies 17 u32 words.
// Source input records remain the historical 16-word packed splats.
// Zero keeps the original u16 endpoint layout. A narrow grid stores two
// exact u8 endpoint pairs per word, owned by the same source invocation.
override PACKED_SPAN_ROWS: u32 = 0u;
struct Params { count:u32, stride:u32, tiles_x:u32, masked:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
@group(0) @binding(3) var<storage,read> camera:array<u32>;
@group(0) @binding(3) var<storage,read_write> device_radii:array<u32>;
@group(0) @binding(4) var<storage,read_write> visible_slots:array<u32>;
@group(0) @binding(3) var<storage,read_write> visible_block_bases:array<u32>;
@group(0) @binding(3) var<storage,read_write> tile_block_totals:array<u32>;
@group(0) @binding(3) var<storage,read> tile_offsets:array<u32>;
var<private> camera_words: array<f32,20>;
fn f(i:u32)->f32{return bitcast<f32>(src[i]);}
fn finite(v:f32)->bool{return abs(v)<=3.402823466e38;}
fn put(i:u32,v:f32){dst[i]=bitcast<u32>(v);}
fn row(i:u32)->vec3<f32>{return vec3<f32>(camera_words[i],camera_words[i+1u],camera_words[i+2u]);}
fn view(v:vec3<f32>)->vec3<f32>{return vec3<f32>(dot(row(0u),v),dot(row(3u),v),dot(row(6u),v));}
fn tile_kept(mask_start: u32, tile_id: u32) -> bool {
 return ((src[mask_start + tile_id / 32u] >> (tile_id % 32u)) & 1u) != 0u;
}
@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if i>=p.count{return;}
 let s=32u+i*16u;
 for(var word=0u;word<20u;word++){camera_words[word]=f(word);}
 project_row(i, s, s+4u, s+8u, s+12u);
 let o=i*17u;
 if p.masked != 0u && dst[o+15u] == 1u {
  let mask_start = 32u + p.count * 16u;
  var count = 0u;
  for (var tile_y = dst[o+11u]; tile_y < dst[o+13u]; tile_y++) {
   for (var tile_x = dst[o+10u]; tile_x < dst[o+12u]; tile_x++) {
    if tile_kept(mask_start, tile_y * p.tiles_x + tile_x) {count++;}
   }
  }
  dst[o+14u]=min(count,0x80000000u);
 }
}
@compute @workgroup_size(64)
fn project_resident(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if i>=p.count{return;}
 let s=i*p.stride;
 for(var word=0u;word<20u;word++){camera_words[word]=bitcast<f32>(camera[word]);}
 project_row(i, s, s+3u, s+7u, s+10u);
 let o=i*17u;
 if p.masked != 0u && dst[o+15u] == 1u {
  var count = 0u;
  for (var tile_y = dst[o+11u]; tile_y < dst[o+13u]; tile_y++) {
   for (var tile_x = dst[o+10u]; tile_x < dst[o+12u]; tile_x++) {
    let tile_id = tile_y * p.tiles_x + tile_x;
    if ((camera[32u + tile_id / 32u] >> (tile_id % 32u)) & 1u) != 0u {count++;}
   }
  }
  dst[o+14u]=min(count,0x80000000u);
 } else if camera[20u] != 0u && dst[o+15u] == 1u {
  let mean = vec2<f32>(bitcast<f32>(dst[o]), bitcast<f32>(dst[o+1u]));
  let cov = vec3<f32>(bitcast<f32>(dst[o+6u]), bitcast<f32>(dst[o+7u]), bitcast<f32>(dst[o+8u]));
  let ellipse = ellipse_support(cov, bitcast<f32>(dst[o+9u]), camera_words[19u]);
  let span_rows = u32(bitcast<f32>(camera[21u]));
  if ellipse.w > 0.0 || span_rows > 0u {
   var count = 0u;
   let columns = vec2<u32>(dst[o+10u], dst[o+12u]);
   var low = 0u;
   for (var row_index = dst[o+11u]; row_index < dst[o+13u]; row_index++) {
    var span = columns;
    if ellipse.w > 0.0 {
     span = ellipse_columns(ellipse, mean, row_index, columns, camera_words[18u]);
    }
    if PACKED_SPAN_ROWS > 0u {
     let base = p.count*17u+i*((PACKED_SPAN_ROWS+1u)/2u);
     let endpoints = span.x | (span.y << 8u);
     if row_index % 2u == 0u {
      low = endpoints;
      dst[base+row_index/2u] = low;
     } else {
      dst[base+row_index/2u] = low | (endpoints << 16u);
     }
    } else if span_rows > 0u {
     dst[p.count*17u+i*span_rows+row_index] = span.x | (span.y << 16u);
    }
    count += span.y - span.x;
   }
   dst[o+14u] = min(count, 0x80000000u);
  }
 }
}
fn project_row(i:u32, position:u32, rotation:u32, scales:u32, logit:u32) {
 let o=i*17u;for(var k=0u;k<17u;k++){dst[o+k]=0u;}
 let relative=vec3<f32>(f(position),f(position+1u),f(position+2u))-row(9u);
 let c=view(relative);
 let depth=-c.z;
 if !finite(depth) {
  put(o+2u,depth);
  dst[o+15u]=2u;
  return;
 }
 if depth<=0.0{return;}
 let opacity=1.0/(1.0+exp(-f(logit)));let cutoff=camera_words[19u];
 if opacity<cutoff{return;}
 let fx=camera_words[12u];let fy=camera_words[13u];let cx=camera_words[14u];let cy=camera_words[15u];
 let w=camera_words[16u];let h=camera_words[17u];let tile=camera_words[18u];
 let pixel=vec2<f32>(fx*c.x/depth+cx,-fy*c.y/depth+cy);
 let jx=vec3<f32>(fx/depth,0.0,clamp(fx*c.x/depth,-0.15*w-cx,1.15*w-cx)/depth);
 let jy=vec3<f32>(0.0,-fy/depth,clamp(-fy*c.y/depth,-0.15*h-cy,1.15*h-cy)/depth);
 let raw_q=vec4<f32>(f(rotation),f(rotation+1u),f(rotation+2u),f(rotation+3u));
 let q=normalize(raw_q);
 let qw=q.x;let x=q.y;let y=q.z;let z=q.w;
 let axes=array<vec3<f32>,3>(vec3<f32>(1.0-2.0*(y*y+z*z),2.0*(x*y+qw*z),2.0*(x*z-qw*y)),
  vec3<f32>(2.0*(x*y-qw*z),1.0-2.0*(x*x+z*z),2.0*(y*z+qw*x)),
  vec3<f32>(2.0*(x*z+qw*y),2.0*(y*z-qw*x),1.0-2.0*(x*x+y*y)));
 var cov=vec3<f32>(0.3,0.0,0.3);
 for(var k=0u;k<3u;k++){
  let axis=view(axes[k])*exp(f(scales+k));let ax=dot(jx,axis);let ay=dot(jy,axis);
  cov+=vec3<f32>(ax*ax,ax*ay,ay*ay);
 }
 let extend=min(3.33,sqrt(2.0*log(opacity/cutoff)));
 let radius=extend*sqrt(vec2<f32>(cov.x,cov.z));let ray=max(depth,length(c));
 let valid_geometry=finite(ray)&&finite(pixel.x)&&finite(pixel.y)&&finite(radius.x)&&finite(radius.y)
   &&finite(cov.x)&&finite(cov.y)&&finite(cov.z);
 let lo=pixel-radius;let hi=pixel+radius;
 if valid_geometry&&(hi.x<=0.0||hi.y<=0.0||lo.x>=w||lo.y>=h){return;}
 let det=cov.x*cov.z-cov.y*cov.y;
 if !valid_geometry||!finite(det) {
  put(o,pixel.x);put(o+1u,pixel.y);put(o+2u,depth);put(o+3u,ray);
  put(o+4u,radius.x);put(o+5u,radius.y);
  put(o+6u,cov.x);put(o+7u,cov.y);put(o+8u,cov.z);put(o+9u,opacity);
  put(o+16u,det);
  dst[o+15u]=3u;
  return;
 }
 if det<=0.0{return;}
 let extent=vec2<u32>(u32(ceil(w/tile)),u32(ceil(h/tile)));
 let bmin=min(vec2<u32>(floor((max(lo,vec2<f32>(0.0))+0.5)/tile)),extent);
 let bmax=min(vec2<u32>(ceil((min(hi,vec2<f32>(w,h))+0.5)/tile)),extent);
 if any(bmin>=bmax){return;}
 put(o,pixel.x);put(o+1u,pixel.y);put(o+2u,depth);put(o+3u,ray);
 var normalized_radius=0.0;
 let clipped_lo=clamp(lo,vec2<f32>(0.0),vec2<f32>(w-1.0,h-1.0));
 let clipped_hi=clamp(hi,vec2<f32>(0.0),vec2<f32>(w-1.0,h-1.0));
 if all(clipped_hi-clipped_lo>vec2<f32>(1e-3)) {
  let world_extend=sqrt(2.0*log(max(255.0*opacity,1.0)));
  let world_radius=exp(max(max(f(scales),f(scales+1u)),f(scales+2u)))*world_extend;
  let distance=length(relative);
  // Inside the support sphere the reference expression is radius/radius.
  // Spell the exact result to avoid reciprocal lowering returning 1+1 ULP.
  if finite(world_radius)&&world_radius>0.0&&distance<=world_radius {normalized_radius=1.0;}
  else {normalized_radius=world_radius/(max(distance,world_radius)+sqrt(max(distance*distance-world_radius*world_radius,0.0)));}
  if !finite(normalized_radius)||normalized_radius<0.0||normalized_radius>1.0 {
   put(o+4u,world_radius);put(o+5u,distance);put(o+9u,opacity);put(o+16u,normalized_radius);
   dst[o+15u]=4u;
   return;
  }
 }
 put(o+16u,normalized_radius);
 put(o+4u,radius.x);put(o+5u,radius.y);put(o+6u,cov.x);put(o+7u,cov.y);put(o+8u,cov.z);put(o+9u,opacity);
 dst[o+10u]=bmin.x;dst[o+11u]=bmin.y;dst[o+12u]=bmax.x;dst[o+13u]=bmax.y;
 let count = (bmax.x - bmin.x) * (bmax.y - bmin.y);
 dst[o+14u]=min(count,0x80000000u);dst[o+15u]=1u;
}
@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if i>=p.count{return;}
 let o=i*17u;for(var k=0u;k<17u;k++){dst[o+k]=src[o+k];}
 var a=src[o+14u];if i>=p.stride {
  let b=src[(i-p.stride)*17u+14u];
  // Saturation is an explicit rejected overflow marker, never a wrapped count.
  if a>=0x80000000u || b>=0x80000000u || a>0x80000000u-b {a=0x80000000u;}else{a+=b;}
 }
 dst[o+14u]=a;
}
fn raster_visits(record:u32,status:u32)->u32{
 if status==1u{
  let tile_size=p.masked;
  let left=src[record+10u]*tile_size;
  let top=src[record+11u]*tile_size;
  let right=(src[record+12u]-1u)*tile_size+min(tile_size,p.stride-(src[record+12u]-1u)*tile_size);
  let bottom=(src[record+13u]-1u)*tile_size+min(tile_size,p.tiles_x-(src[record+13u]-1u)*tile_size);
  return (right-left)*(bottom-top);
 }
 return 0u;
}
@compute @workgroup_size(64)
fn projection_metadata(@builtin(global_invocation_id) gid:vec3<u32>){
 let index=gid.x;
 if index>=p.count{return;}
 let record=index*17u;
 let status=src[record+15u];
 dst[index*3u]=status;
 dst[index*3u+1u]=src[record+16u];
 dst[index*3u+2u]=raster_visits(record,status);
 if index+1u==p.count{dst[p.count*3u]=src[record+14u];}
}

struct ProjectionSummary {low:u32,high:u32,bad_row:u32,status:u32,pairs:u32}
var<workgroup> summaries:array<ProjectionSummary,64>;
var<workgroup> visibility_masks:array<vec2<u32>,64>;

fn merge_summary(left:ProjectionSummary,right:ProjectionSummary)->ProjectionSummary{
 let low=left.low+right.low;
 let high=left.high+right.high+u32(low<left.low);
 let earlier=right.bad_row<left.bad_row;
 let pairs=min(left.pairs,0x80000000u-right.pairs)+right.pairs;
 return ProjectionSummary(low,high,min(left.bad_row,right.bad_row),select(left.status,right.status,earlier),pairs);
}

fn reduce_summary(lane:u32,value:ProjectionSummary,compact:bool,visible:bool)->ProjectionSummary{
 summaries[lane]=value;
 if compact{
  let bit=select(0u,1u<<(lane%32u),visible);
  visibility_masks[lane]=select(vec2<u32>(0u,bit),vec2<u32>(bit,0u),lane<32u);
 }
 workgroupBarrier();
 for(var offset=32u;offset>0u;offset/=2u){
  if lane<offset{
   summaries[lane]=merge_summary(summaries[lane],summaries[lane+offset]);
   if compact{visibility_masks[lane]|=visibility_masks[lane+offset];}
  }
  workgroupBarrier();
 }
 return summaries[0];
}

fn store_summary(at:u32,value:ProjectionSummary){
 dst[at]=value.low;
 dst[at+1u]=value.high;
 dst[at+2u]=value.bad_row;
 dst[at+3u]=value.status;
 dst[at+4u]=value.pairs;
}

fn device_summary(index:u32)->ProjectionSummary{
 var value=ProjectionSummary(0u,0u,0xffffffffu,0u,0u);
 if index<p.count{
  let record=index*17u;
  let status=src[record+15u];
  let bits=src[record+16u];
  let radius=bitcast<f32>(bits);
  if status!=0u && (status!=1u || !(radius>=0.0 && radius<=1.0)){
   value.bad_row=index;
   value.status=status;
  }
  device_radii[index]=select(0xffffffffu,bits,status==1u);
  value.low=raster_visits(record,status);
  value.pairs=min(src[record+14u],0x80000000u);
 }
 return value;
}

@compute @workgroup_size(64)
fn projection_device_metadata(
 @builtin(global_invocation_id) gid:vec3<u32>,
 @builtin(local_invocation_index) lane:u32,
 @builtin(workgroup_id) group:vec3<u32>,
){
 let summary=reduce_summary(lane,device_summary(gid.x),false,false);
 if lane==0u{store_summary(5u*group.x,summary);}
}

@compute @workgroup_size(64)
fn projection_compact_metadata(
 @builtin(global_invocation_id) gid:vec3<u32>,
 @builtin(local_invocation_index) lane:u32,
 @builtin(workgroup_id) group:vec3<u32>,
){
 let index=gid.x;
 let value=device_summary(index);
 var visible=false;
 if index<p.count{visible=src[index*17u+15u]==1u;}
 let summary=reduce_summary(lane,value,true,visible);
 let mask=visibility_masks[0];
 if index<p.count{
  let preceding=(1u<<(lane%32u))-1u;
  let rank=select(countOneBits(mask.x)+countOneBits(mask.y&preceding),countOneBits(mask.x&preceding),lane<32u);
  visible_slots[index]=select(0xffffffffu,rank,visible);
 }
 if lane==0u{
  store_summary(6u*group.x,summary);
  dst[6u*group.x+5u]=countOneBits(mask.x)+countOneBits(mask.y);
 }
}

fn load_summary(at:u32)->ProjectionSummary{
 return ProjectionSummary(src[at],src[at+1u],src[at+2u],src[at+3u],src[at+4u]);
}

@compute @workgroup_size(64)
fn projection_reduce_metadata(@builtin(local_invocation_index) lane:u32){
 var value=ProjectionSummary(0u,0u,0xffffffffu,0u,0u);
 for(var group=lane;group<p.count;group+=64u){
  value=merge_summary(value,load_summary(5u*group));
 }
 let summary=reduce_summary(lane,value,false,false);
 if lane==0u{store_summary(0u,summary);}
}

@compute @workgroup_size(64)
fn projection_reduce_compact_metadata(@builtin(local_invocation_index) lane:u32){
 let lane_length=(p.count+63u)/64u;
 let begin=lane*lane_length;
 let end=min(begin+lane_length,p.count);
 var value=ProjectionSummary(0u,0u,0xffffffffu,0u,0u);
 var total=0u;
 for(var block=begin;block<end;block++){
  let at=6u*block;
  value=merge_summary(value,load_summary(at));
  total+=src[at+5u];
 }
 var base=lane_base(lane,total);
 for(var block=begin;block<end;block++){
  visible_block_bases[p.stride+block]=base;
  base+=src[6u*block+5u];
 }
 let summary=reduce_summary(lane,value,false,false);
 if lane==0u{store_summary(0u,summary);}
 if lane==63u{dst[5u]=base;}
}

const TILE_SCAN_BLOCK_SIZE:u32=1024u;
var<workgroup> block_counts:array<u32,TILE_SCAN_BLOCK_SIZE>;
var<workgroup> lane_totals:array<u32,64>;

fn lane_base(lane:u32,total:u32)->u32{
 lane_totals[lane]=total;
 workgroupBarrier();
 var base=0u;
 for(var previous=0u;previous<lane;previous++){base+=lane_totals[previous];}
 return base;
}

@compute @workgroup_size(64)
fn scan_tile_counts(
 @builtin(local_invocation_index) lane:u32,
 @builtin(workgroup_id) group:vec3<u32>,
){
 let block_start=group.x*TILE_SCAN_BLOCK_SIZE;
 let length=min(TILE_SCAN_BLOCK_SIZE,p.count-block_start);
 for(var item=lane;item<TILE_SCAN_BLOCK_SIZE;item+=64u){
  var count=0u;
  if item<length{count=src[(block_start+item)*17u+14u];}
  block_counts[item]=count;
 }
 workgroupBarrier();
 let begin=lane*(TILE_SCAN_BLOCK_SIZE/64u);
 let end=begin+TILE_SCAN_BLOCK_SIZE/64u;
 var total=0u;
 for(var item=begin;item<end;item++){total+=block_counts[item];}
 var offset=lane_base(lane,total);
 for(var item=begin;item<end;item++){
  let count=block_counts[item];
  block_counts[item]=offset;
  offset+=count;
 }
 if lane==63u{tile_block_totals[group.x]=offset;}
 workgroupBarrier();
 for(var item=lane;item<length;item+=64u){dst[block_start+item]=block_counts[item];}
}

@compute @workgroup_size(64)
fn scan_tile_blocks(@builtin(local_invocation_index) lane:u32){
 let lane_length=(p.stride+63u)/64u;
 let begin=lane*lane_length;
 let end=min(begin+lane_length,p.stride);
 var total=0u;
 for(var block=begin;block<end;block++){total+=src[block];}
 var offset=lane_base(lane,total);
 for(var block=begin;block<end;block++){
  dst[p.count+block]=offset;
  offset+=src[block];
 }
}

@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if i>=p.count{return;}
 let o=i*17u;if src[o+15u]!=1u{return;}
 var at=0u;if i>0u{at=src[(i-1u)*17u+14u];}
 emit_intersections(i,at);
}

fn emission_ellipse(offset:u32)->vec4<f32> {
 if p.masked == 0u || stored_span_rows() > 0u { return vec4<f32>(0.0); }
 let cov = vec3<f32>(f(offset+6u), f(offset+7u), f(offset+8u));
 return ellipse_support(cov, f(offset+9u), bitcast<f32>(p.masked));
}

fn stored_span_rows()->u32 {
 if PACKED_SPAN_ROWS > 0u { return PACKED_SPAN_ROWS; }
 return (arrayLength(&src) - p.count*17u) / p.count;
}

fn emission_columns(offset:u32, row_index:u32, ellipse:vec4<f32>)->vec2<u32> {
 if PACKED_SPAN_ROWS > 0u {
  let base = p.count*17u+(offset/17u)*((PACKED_SPAN_ROWS+1u)/2u);
  let ends = src[base+row_index/2u] >> ((row_index%2u)*16u);
  return vec2<u32>(ends & 255u, (ends >> 8u) & 255u);
 }
 let span_rows = stored_span_rows();
 if span_rows > 0u {
  let packed = src[p.count*17u+(offset/17u)*span_rows+row_index];
  return vec2<u32>(packed & 0xffffu, packed >> 16u);
 }
 let columns = vec2<u32>(src[offset+10u], src[offset+12u]);
 if ellipse.w <= 0.0 { return columns; }
 let mean = vec2<f32>(f(offset), f(offset+1u));
 return ellipse_columns(ellipse, mean, row_index, columns, f32(p.stride));
}

@compute @workgroup_size(64)
fn validate_tile_emission(@builtin(global_invocation_id) gid:vec3<u32>){
 let i = gid.x;
 if i >= p.count { return; }
 let offset = i * 17u;
 let expected = src[offset+14u];
 let status = src[offset+15u];
 dst[i] = 0xffffffffu;
 if status == 0u && expected == 0u { dst[i] = 0u; return; }
 if status != 1u || expected >= 0x80000000u { return; }
 let left = src[offset+10u];
 let top = src[offset+11u];
 let right = src[offset+12u];
 let bottom = src[offset+13u];
 if left > right || top > bottom || right > p.tiles_x { return; }
 if left == right || top == bottom {
  if expected == 0u { dst[i] = 0u; }
  return;
 }
 if bottom-1u > (0xffffffffu-(right-1u))/p.tiles_x { return; }
 let span_rows = stored_span_rows();
 if span_rows > 0u && bottom > span_rows { return; }
 let ellipse = emission_ellipse(offset);
 if span_rows == 0u && ellipse.w <= 0.0 {
  let width = right-left;
  let height = bottom-top;
  if expected / width == height && expected % width == 0u { dst[i] = expected; }
  return;
 }
 var count = 0u;
 for (var row_index = top; row_index < bottom; row_index++) {
  let span = emission_columns(offset, row_index, ellipse);
  if span.x < left || span.y > right || span.x > span.y { return; }
  let width = span.y-span.x;
  if width > expected-count { return; }
  count += width;
 }
 if count == expected { dst[i] = count; }
}

@compute @workgroup_size(64)
fn reduce_tile_verification(@builtin(local_invocation_index) lane:u32){
 var summary=ProjectionSummary(0u,0u,0xffffffffu,0u,0u);
 for(var index=lane;index<p.count;index+=64u){
  let count=src[index];
  if count==0xffffffffu{
   summary.bad_row=min(summary.bad_row,index);
  }else{
   summary.pairs+=min(count,0x80000000u-summary.pairs);
  }
 }
 let total=reduce_summary(lane,summary,false,false);
 if lane==0u{
  dst[0]=total.bad_row;
  dst[1]=total.pairs;
 }
}

@compute @workgroup_size(64)
fn emit_tile_offsets(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if i>=p.count||src[i*17u+15u]!=1u{return;}
 var at=tile_offsets[i];
 if p.count>TILE_SCAN_BLOCK_SIZE{at+=tile_offsets[p.count+i/TILE_SCAN_BLOCK_SIZE];}
 let offset = i * 17u;
 let ellipse = emission_ellipse(offset);
 for (var row_index = src[offset+11u]; row_index < src[offset+13u]; row_index++) {
  let span = emission_columns(offset, row_index, ellipse);
  for (var column = span.x; column < span.y; column++) {
   dst[at*2u] = row_index * p.tiles_x + column;
   dst[at*2u+1u] = i;
   at++;
  }
 }
}

fn emit_intersections(i:u32,start:u32){
 let o=i*17u;
 var at=start;
 for(var y=src[o+11u];y<src[o+13u];y++){
  for(var x=src[o+10u];x<src[o+12u];x++){
   let tile_id = y * p.tiles_x + x;
   if p.masked != 0u && !tile_kept(p.count * 17u, tile_id) {
    continue;
   }
   dst[at*2u]=tile_id;dst[at*2u+1u]=i;at++;
  }
 }
}
