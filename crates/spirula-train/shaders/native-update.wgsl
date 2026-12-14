// spirula-shader: native-update version: 1
// Pinned native fp32 optimizer, explicit Apple/MoltenVK post-scale profile.
// Layout: [parameters D, data gradients D, m1 D, m2 D, radius/step/visits/score].
struct Params { v: array<vec4<u32>,8> }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> input: array<u32>;
@group(0) @binding(2) var<storage,read_write> output: array<u32>;
@group(0) @binding(2) var<storage,read_write> publication_status: array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> projection_radii: array<u32>;
@group(0) @binding(4) var<storage,read> projection_gradients: array<u32>;
@group(0) @binding(5) var<storage,read> color_gradients: array<u32>;
var<workgroup> invalid_color_rows: array<atomic<u32>, 4>;
var<private> r: array<f32,540>;
var<private> dim: u32;
const B1:f32=0.9; const B2:f32=0.999; const EPS:f32=1e-15; const C0:f32=0.28209479177387814;
fn word(i:u32)->u32 {return p.v[i/4u][i%4u];}
fn c(i:u32)->f32 {return bitcast<f32>(word(8u+i));}
fn flag(bit:u32)->bool {return (word(4u)&bit)!=0u;}
fn model_word(row: u32, column: u32, dimension: u32) -> u32 {
    if !flag(4096u) { return row * (4u * dimension + 4u) + column; }
    if column >= 4u * dimension { return 48u * row + 44u + column - 4u * dimension; }
    let plane = column / dimension;
    let field = column % dimension;
    if field < 11u { return 48u * row + 11u * plane + field; }
    let width = dimension - 11u;
    return 48u * word(0u) + width * (plane * word(0u) + row) + field - 11u;
}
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
fn copy_model_row(row: u32, dimension: u32, stride: u32) {
    let destination = row * stride;
    for (var column = 0u; column < dimension; column++) {
        output[destination + column] = input[model_word(row, column, dimension)];
    }
}
fn step_input_row(row: u32, dimension: u32) -> u32 {
    let base = word(0u) * (4u * dimension + 4u);
    if flag(1024u) { return base + step_metadata_words() * word(0u) + row * 11u; }
    return base + row * select(dimension + 2u, 13u, flag(256u));
}
fn step_color_row(row: u32, dimension: u32) -> u32 {
    return step_input_row(word(0u), dimension) + row * (dimension - 11u);
}
fn step_metadata_words() -> u32 {
    return select(2u, 1u, flag(2048u));
}
fn step_metadata_row(row: u32, dimension: u32) -> u32 {
    if flag(1024u) { return word(0u) * (4u * dimension + 4u) + step_metadata_words() * row; }
    return step_input_row(row, dimension) + select(dimension, 11u, flag(256u));
}
fn source_age(row: u32, dimension: u32) -> u32 {
    if flag(16384u) {
        return input[model_word(row, 4u * dimension + 1u, dimension)] + 1u;
    }
    if flag(128u) {
        return input[step_metadata_row(row, dimension) + step_metadata_words() - 1u];
    }
    return input[row * (4u * dimension + 4u) + 4u * dimension + 1u];
}
@compute @workgroup_size(64)
fn native_read_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= word(0u) { return; }
    let dimension = word(2u);
    let stride = dimension + 5u;
    let source = row * (4u * dimension + 4u);
    let metadata = row * stride + dimension;
    copy_model_row(row, dimension, stride);
    var valid = true;
    for (var column = 0u; column < dimension; column++) {
        let first = bitcast<f32>(input[model_word(row, 2u * dimension + column, dimension)]);
        let second = bitcast<f32>(input[model_word(row, 3u * dimension + column, dimension)]);
        valid = valid && input[model_word(row, dimension + column, dimension)] == 0u
            && finite(first) && finite(second) && second >= 0.0;
    }
    let rotation = vec4<f32>(
        bitcast<f32>(input[model_word(row, 3u, dimension)]), bitcast<f32>(input[model_word(row, 4u, dimension)]),
        bitcast<f32>(input[model_word(row, 5u, dimension)]), bitcast<f32>(input[model_word(row, 6u, dimension)]),
    );
    let norm = dot(rotation, rotation);
    valid = valid && finite(norm) && norm > 0.0;
    for (var field = 0u; field < 4u; field++) {
        output[metadata + field] = input[model_word(row, 4u * dimension + field, dimension)];
    }
    output[metadata + 4u] = select(0u, 1u, valid);
}
fn window_publication_row(row: u32) -> u32 {
    return word(0u) * (4u * dim + 4u) + 2u * row;
}
fn next_visits(visits: u32, rendered: bool) -> u32 {
    let missing = select(min((visits >> 16u) + 1u, 65535u), 0u, rendered);
    return min((visits & 65535u) + u32(rendered), 65535u) | (missing << 16u);
}
fn publish_window_row(row: u32, radius: u32, age: u32, columns: u32, color_valid: bool, rendered: bool) {
    let rotation = vec4<f32>(r[3u], r[4u], r[5u], r[6u]);
    let norm = dot(rotation, rotation);
    var valid = color_valid && finite(norm) && norm > 0.0
        && bitcast<f32>(radius) >= 0.0 && bitcast<f32>(radius) <= 1.0
        && bitcast<u32>(r[4u * dim]) == radius
        && bitcast<u32>(r[4u * dim + 1u]) == age;
    for (var column = 0u; column < columns; column++) {
        let first = r[2u * dim + column];
        let second = r[3u * dim + column];
        valid = valid && bitcast<u32>(r[dim + column]) == 0u
            && finite(r[column]) && finite(first) && finite(second) && second >= 0.0;
    }
    let visits = bitcast<u32>(r[4u * dim + 2u]);
    let score = r[4u * dim + 3u];
    if flag(8192u) {
        let previous = input[model_word(row, 4u * dim + 2u, dim)];
        valid = valid && age > 0u && age <= 0x7fffffffu
            && visits == next_visits(previous, rendered) && finite(score) && score >= 0.0;
    }
    let destination = window_publication_row(row);
    output[destination] = visits;
    output[destination + 1u] = select(0x7fc00000u, bitcast<u32>(score), valid);
}

// Growth kernels use count/dimension from the normal update uniform. The
// second word is the source row count for resize and the pair count for split.
@compute @workgroup_size(64)
fn native_refinement_resize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let previous = word(1u);
    if row >= previous { return; }
    let count = word(0u);
    let width = word(2u) - 11u;
    for (var column = 0u; column < 48u; column++) {
        let at = 48u * row + column;
        output[at] = input[at];
    }
    for (var plane = 0u; plane < 4u; plane++) {
        let source_offset = 48u * previous + width * (plane * previous + row);
        let dest_offset = 48u * count + width * (plane * count + row);
        for (var column = 0u; column < width; column++) {
            output[dest_offset + column] = input[source_offset + column];
        }
    }
}

@compute @workgroup_size(64)
fn native_refinement_split(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    if pair >= word(1u) { return; }
    // The resident owner validates the compact device-generated pair pass before dispatch.
    let src = input[3u * pair];
    let dst = input[3u * pair + 1u];
    let opacity = input[3u * pair + 2u];
    let dimension = word(2u);
    let source_offset = 48u * src;
    let dest_offset = 48u * dst;
    let scale = vec3(bitcast<f32>(output[source_offset + 7u]), bitcast<f32>(output[source_offset + 8u]),
                     bitcast<f32>(output[source_offset + 9u]));
    let q = normalize(vec4(bitcast<f32>(output[source_offset + 3u]), bitcast<f32>(output[source_offset + 4u]),
                           bitcast<f32>(output[source_offset + 5u]), bitcast<f32>(output[source_offset + 6u])));
    var axis = 2u;
    if scale.x > scale.y && scale.x > scale.z {
        axis = 0u;
    } else if scale.y > scale.z {
        axis = 1u;
    }
    let delta = rotation(q)[axis] * (0.5 * exp(max(max(scale.x, scale.y), scale.z)));
    for (var i = 0u; i < 3u; i++) {
        let mean = bitcast<f32>(output[source_offset + i]);
        let next_scale = scale[i] + select(-0.1625189, -0.69314718, i == axis);
        output[source_offset + i] = bitcast<u32>(mean - delta[i]);
        output[dest_offset + i] = bitcast<u32>(mean + delta[i]);
        output[source_offset + 7u + i] = bitcast<u32>(next_scale);
        output[dest_offset + 7u + i] = bitcast<u32>(next_scale);
    }
    for (var i = 3u; i < 7u; i++) {
        output[dest_offset + i] = output[source_offset + i];
    }
    output[source_offset + 10u] = opacity;
    output[dest_offset + 10u] = opacity;
    for (var field = 0u; field < dimension; field++) {
        if field >= 11u {
            output[model_word(dst, field, dimension)] = output[model_word(src, field, dimension)];
        }
        for (var plane = 1u; plane < 4u; plane++) {
            output[model_word(dst, plane * dimension + field, dimension)] = 0u;
        }
    }
    output[dest_offset + 45u] = 0u;
    output[source_offset + 46u] = 0u;
    output[dest_offset + 46u] = 0u;
    output[dest_offset + 47u] = output[source_offset + 47u];
}

@compute @workgroup_size(64)
fn native_validate_publication(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let row = invocation.x;
    if row >= word(0u) { return; }
    let offset = word(0u) * (4u * word(2u) + 4u) + 2u * row;
    let score = bitcast<f32>(input[offset + 1u]);
    if !finite(score) || score < 0.0 {
        atomicMax(&publication_status[0], row + 1u);
    }
}
fn plain_color_update(id:u32,j:u32,n:u32,cap:u32,sh:u32,grad:f32,state:vec3<f32>)->vec3<f32>{
 let isdc=j<14u;let width=select(dim-14u,3u,isdc);let cell=select(j-14u,j-11u,isdc);
 var stride=width;if flag(64u){stride=cap*width/n;}
 let column=(id*width+cell)%stride;
 let sb=!isdc&&dim-14u>sh&&column>=sh;
 var lr=c(5u);if isdc{lr=c(4u);}else if sb{lr=c(6u);}
 let x=state.x;var g=select(0.0,c(7u)*grad,finite(grad));
 if !sb{
  var reg_width=stride;if dim-14u>sh{reg_width=sh;}
  var decay=2.0*c(17u)/f32(n*reg_width);var off=0.0;
  if isdc{decay=2.0*c(16u)/3.0;if flag(64u){decay=2.0*(c(16u)*f32(n))/f32(n*stride);}off=0.5/C0;}
  g+=decay*(max(x-off,0.0)+min(x+off,0.0));
 }
 let oldm=select(0.0,state.y,finite(state.y));let oldv=select(0.0,state.z,finite(state.z));
 var color_step=f32(word(5u));
 if flag(8u){let source=(id*width+cell)/stride;color_step=f32(bitcast<i32>(source_age(source,dim)));}
 let bc=geometry_bias(color_step);
 let m=B1*oldm+(1.0-B1)*g;
 let v=B2*oldv+(1.0-B2)*g*g;
 let delta=-(lr*(1.0/bc.x))*m/(sqrt(max(v*(1.0/bc.y),0.0))+EPS);
 let next=x+delta;
 return vec3(select(x,next,finite(next)),select(oldm,m,finite(m)),select(oldv,v,finite(v)));
}
fn store_plain_color_coefficient(id:u32,j:u32,n:u32,cap:u32,sh:u32,gradient:f32)->bool{
 let param=model_word(id,j,dim);let first=model_word(id,2u*dim+j,dim);let second=model_word(id,3u*dim+j,dim);
 let state=bitcast<vec3<f32>>(vec3(input[param],input[first],input[second]));
 let next=plain_color_update(id,j,n,cap,sh,gradient,state);
 output[param]=bitcast<u32>(next.x);output[first]=bitcast<u32>(next.y);output[second]=bitcast<u32>(next.z);
 return finite(next.x)&&finite(next.y)&&finite(next.z)&&next.z>=0.0;
}
fn stream_plain_color(id:u32,n:u32,cap:u32)->bool{
 let source=step_input_row(id,dim);
 let color=step_color_row(id,dim);
 let sh=word(3u);
 var valid=true;
 for(var j=11u;j<dim;j++){
  let grad=select(source+j,color+j-11u,flag(256u));
  let coefficient_valid=store_plain_color_coefficient(id,j,n,cap,sh,bitcast<f32>(input[grad]));
  valid=valid&&coefficient_valid;
 }
 return valid;
}
@compute @workgroup_size(64)
fn native_scatter_projection(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= word(0u) { return; }
    let source = 16u * row;
    let pose = step_input_row(row, word(2u));
    for (var column = 0u; column < 11u; column++) {
        output[pose + column] = input[source + column + select(0u, 1u, column >= 3u)];
    }
    if input[source + 15u] != 0u { output[pose] = 0x7fc00000u; }
}
@compute @workgroup_size(64)
fn native_scatter_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= word(6u) { return; }
    let dimension = word(2u);
    let row = word(1u) + gid.x;
    let source = gid.x * (dimension - 5u);
    let pose = step_input_row(row, dimension);
    let color = step_color_row(row, dimension);
    var valid = finite(bitcast<f32>(output[pose]));
    for (var column = 0u; column < dimension - 5u; column++) {
        valid = valid && finite(bitcast<f32>(input[source + column]));
    }
    for (var axis = 0u; axis < 3u; axis++) {
        let sum = bitcast<f32>(output[pose + axis]) + bitcast<f32>(input[source + 6u + axis]);
        valid = valid && finite(sum);
        output[pose + axis] = bitcast<u32>(sum);
        output[color + axis] = input[source + 3u + axis];
    }
    for (var column = 3u; column < dimension - 11u; column++) {
        output[color + column] = input[source + 6u + column];
    }
    if !valid { output[pose] = 0x7fc00000u; }
}
@compute @workgroup_size(64)
fn native_update(@builtin(global_invocation_id) gid:vec3<u32>){
 native_update_row(gid.x,false,0u);
}
@compute @workgroup_size(64)
fn native_update_device_radii(@builtin(global_invocation_id) gid:vec3<u32>){
 let id=gid.x;
 if id>=word(0u){return;}
 let radius=projection_radii[id];
 native_update_row(id,true,select(radius,0u,radius==0xffffffffu));
}
@compute @workgroup_size(64)
fn native_update_device_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    update_device_gradient_geometry(gid.x, false);
}
@compute @workgroup_size(64)
fn native_update_device_geometry(@builtin(global_invocation_id) gid: vec3<u32>) {
    update_device_gradient_geometry(gid.x, true);
}
@compute @workgroup_size(64, 4)
fn native_update_device_color(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if local.x == 0u { atomicStore(&invalid_color_rows[local.y], 0u); }
    workgroupBarrier();
    let chunk_row = 4u * (group.y * grid.x + group.x) + local.y;
    let id = word(31u) + chunk_row;
    dim = word(2u);
    let column = 11u + local.x;
    if chunk_row < word(7u) && column < dim {
        if !update_device_color_coefficient(id, chunk_row, column) {
            atomicOr(&invalid_color_rows[local.y], 1u);
        }
    }
    workgroupBarrier();
    if chunk_row < word(7u) && local.x == 0u {
        output[window_publication_row(id)] = atomicLoad(&invalid_color_rows[local.y]);
    }
}
fn update_device_color_coefficient(id: u32, chunk_row: u32, column: u32) -> bool {
    let color_source = chunk_row * (dim - 5u);
    let index = select(column - 5u, column - 8u, column < 14u);
    let gradient = bitcast<f32>(color_gradients[color_source + index]);
    return update_color_value(id, column, gradient);
}
fn update_color_value(id:u32, column:u32, gradient:f32) -> bool {
    let valid = store_plain_color_coefficient(id, column, word(0u), word(1u), word(3u), gradient);
    return finite(gradient) && valid;
}
fn update_device_gradient_geometry(chunk_row: u32, color_precomputed: bool) {
    if chunk_row >= word(7u) { return; }
    let id = word(31u) + chunk_row;
    dim = word(2u);
    let color_source = chunk_row * (dim - 5u);
    let valid = load_device_gradients(id, color_source);
    finish_geometry(id, chunk_row, color_precomputed, valid);
}
fn finish_geometry(id:u32, chunk_row:u32, color_precomputed:bool, gradients_valid:bool) {
    if !gradients_valid {
        output[window_publication_row(id) + 1u] = 0x7fc00000u;
        return;
    }
    let count = word(0u);
    let capacity = word(1u);
    let words = 4u * dim + 4u;
    let raw_radius = projection_radii[id];
    let radius = select(raw_radius, 0u, raw_radius == 0xffffffffu);
    let age = source_age(id, dim);
    load_window_row(id, words, 11u);
    r[4u * dim] = bitcast<f32>(radius);
    r[4u * dim + 1u] = bitcast<f32>(age);
    let rendered = r[dim + 10u] != 0.0;
    update_parameters(id, count, capacity, 11u);
    var valid = true;
    if color_precomputed {
        valid = output[window_publication_row(id)] == 0u;
    } else {
        for (var column = 11u; column < dim; column++) {
            let coefficient_valid = update_device_color_coefficient(id, chunk_row, column);
            valid = valid && coefficient_valid;
        }
    }
    store_window_row(id, words, 11u);
    publish_window_row(id, radius, age, 11u, valid, rendered);
}
fn load_device_gradients(id: u32, color_source: u32) -> bool {
    let pose_source = 16u * id;
    var valid = projection_gradients[pose_source + 15u] == 0u;
    for (var axis = 0u; axis < 3u; axis++) {
        r[dim + axis] = bitcast<f32>(projection_gradients[pose_source + axis]);
    }
    for (var column = 3u; column < 11u; column++) {
        r[dim + column] = bitcast<f32>(projection_gradients[pose_source + column + 1u]);
    }
    return merge_color_direction(color_source, valid);
}
fn merge_color_direction(color_source:u32, pose_valid:bool) -> bool {
    var valid = pose_valid;
    for (var axis = 0u; axis < 3u; axis++) {
        let rgb = bitcast<f32>(color_gradients[color_source + axis]);
        let direction = bitcast<f32>(color_gradients[color_source + 6u + axis]);
        let mean = r[dim + axis] + direction;
        valid = valid && finite(rgb) && finite(direction) && finite(mean);
        r[dim + axis] = mean;
    }
    return valid;
}
fn load_window_row(row: u32, words: u32, columns: u32) {
    for (var column = 0u; column < columns; column++) {
        r[column] = bitcast<f32>(input[model_word(row, column, dim)]);
        r[2u * dim + column] = bitcast<f32>(input[model_word(row, 2u * dim + column, dim)]);
        r[3u * dim + column] = bitcast<f32>(input[model_word(row, 3u * dim + column, dim)]);
    }
    for (var column = 4u * dim; column < words; column++) {
        r[column] = bitcast<f32>(input[model_word(row, column, dim)]);
    }
}

fn store_window_row(row: u32, words: u32, columns: u32) {
    for (var column = 0u; column < columns; column++) {
        output[model_word(row, column, dim)] = bitcast<u32>(r[column]);
        output[model_word(row, 2u * dim + column, dim)] = bitcast<u32>(r[2u * dim + column]);
        output[model_word(row, 3u * dim + column, dim)] = bitcast<u32>(r[3u * dim + column]);
    }
    for (var column = 4u * dim; column < words; column++) {
        output[model_word(row, column, dim)] = bitcast<u32>(r[column]);
    }
}

fn native_update_row(id:u32,device_radius:bool,device_radius_bits:u32){
 let n=word(0u);let cap=word(1u);if id>=select(cap,n,word(6u)!=0u){return;}
 dim=word(2u);let words=4u*dim+4u;let base=id*words;
 let warm_window=flag(512u);
 let stream_color=warm_window&&!flag(2u);
 let row_columns=select(dim,11u,stream_color);
 if warm_window{
  load_window_row(id,words,row_columns);
 }else{
  for(var j=0u;j<words;j++){r[j]=bitcast<f32>(input[base+j]);}
 }
 var radius=0u;
 var age=0u;
 if flag(128u){
  let source=step_input_row(id,dim);
  if flag(256u){
   if !finite(bitcast<f32>(input[source])){
    if warm_window{
     output[window_publication_row(id)+1u]=0x7fc00000u;
    }else{
     output[base+dim]=1u;
    }
    return;
   }
   let color=step_color_row(id,dim);
   for(var j=0u;j<11u;j++){r[dim+j]=bitcast<f32>(input[source+j]);}
   for(var j=11u;j<row_columns;j++){r[dim+j]=bitcast<f32>(input[color+j-11u]);}
  }else{
   for(var j=0u;j<row_columns;j++){r[dim+j]=bitcast<f32>(input[source+j]);}
  }
  let metadata=step_metadata_row(id,dim);
  radius=select(input[metadata],device_radius_bits,device_radius);
  age=source_age(id,dim);
  r[4u*dim]=bitcast<f32>(radius);
  r[4u*dim+1u]=bitcast<f32>(age);
 }
 let rendered=r[dim+10u]!=0.0;
 if id<n{update_parameters(id,n,cap,row_columns);}
 if warm_window{
  var color_valid=true;
  if stream_color{color_valid=stream_plain_color(id,n,cap);}
  store_window_row(id,words,row_columns);
  publish_window_row(id,radius,age,row_columns,color_valid,rendered);
 }else{
  for(var j=0u;j<words;j++){output[model_word(id,j,dim)]=bitcast<u32>(r[j]);}
 }
}
fn update_parameters(id:u32,n:u32,cap:u32,row_columns:u32){
 var step=f32(word(5u));if flag(8u){step=f32(bitcast<i32>(bitcast<u32>(r[4u*dim+1u])));}
 let bias=geometry_bias(step);let bc1=bias.x;let bc2=bias.y;
 let s0=vec3(r[7u],r[8u],r[9u]);let q=normalize(vec4(r[3u],r[4u],r[5u],r[6u]));let op0=r[10u];
 let rendered=r[dim+10u]!=0.0;
 r[4u*dim+2u]=bitcast<f32>(next_visits(bitcast<u32>(r[4u*dim+2u]),rendered));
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
 for(var j=11u;j<row_columns;j++){
  if flag(2u){
   let isdc=j<14u;let sb=!isdc&&j-14u>=sh;
   var lr=c(5u);if isdc{lr=c(4u);}else if sb{lr=c(6u);}
   var g=c(7u)*r[dim+j];let x=r[j];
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
   let next=plain_color_update(id,j,n,cap,sh,r[dim+j],vec3(r[j],r[2u*dim+j],r[3u*dim+j]));
   r[j]=next.x;r[2u*dim+j]=next.y;r[3u*dim+j]=next.z;
  }
 }
 if flag(16u){for(var j=dim;j<dim+row_columns;j++){r[j]=0.0;}}
}
