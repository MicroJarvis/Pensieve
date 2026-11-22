// spirula-shader: raster-vjp version: 1
// Composite ABI + eight gradient words/pixel; gradient rows, footer, then source scores.
struct Params { count:u32, sources:u32, pairs:u32, diagnostics:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> backward:array<u32>;
fn f(i:u32)->f32 {return bitcast<f32>(src[i]);}
fn v3(i:u32)->vec3<f32> {return vec3<f32>(f(i),f(i+1u),f(i+2u));}
fn finite(v:f32)->bool {return abs(v)<=3.402823466e38;}
fn soff()->u32 {return 16u+16u*p.sources;}
fn roff()->u32 {return soff()+4u*p.pairs;}
fn micro_bit(x: u32, y: u32) -> u32 { return 1u << (2u * (y / 8u % 2u) + x / 8u % 2u); }
fn gradient_rows()->u32 {return select(p.sources,p.count,COMPACT_GRADIENTS);}
fn counters()->u32 {return 16u*gradient_rows();}
fn score_mode()->u32 {return p.diagnostics >> 1u;}
fn score_num(source:u32)->u32 {return counters() + 16u + source;}
fn score_den(source:u32)->u32 {return score_num(source) + p.sources;}
fn invalid(){atomicOr(&dst[counters()+15u],1u);}
fn add_float(at:u32,value:f32) {
    if value==0.0 {return;}
    if !finite(value) {invalid();return;}
    var old=atomicLoad(&dst[at]);var retries=0u;
    loop {
        let sum=bitcast<f32>(old)+value;
        if !finite(sum) {invalid();return;}
        let exchanged=atomicCompareExchangeWeak(&dst[at],old,bitcast<u32>(sum));
        if exchanged.exchanged {break;}
        old=exchanged.old_value;retries++;
    }
    atomicMax(&dst[counters()+4u],retries);
}
fn alpha(at:u32,px:vec2<f32>)->vec2<f32> {
    let cov=v3(at+6u);let det=cov.x*cov.z-cov.y*cov.y;
    let delta=vec2<f32>(f(at),f(at+1u))-px;
    let sigma=0.5*((cov.z/det)*delta.x*delta.x+(cov.x/det)*delta.y*delta.y)
        -(cov.y/det)*delta.x*delta.y;
    if !finite(det)||det<=0.0||!finite(sigma) {invalid();return vec2<f32>(0.0);}
    if sigma<0.0 {return vec2<f32>(0.0);}
    let raw=f(at+9u)*exp(-sigma);
    if !finite(raw) {invalid();return vec2<f32>(0.0);}
    return vec2<f32>(min(raw,0.999),raw);
}
@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;
    if i<=gradient_rows() {
        for(var k=0u;k<16u;k++){atomicStore(&dst[16u*i+k],0u);}
    }
    if i<p.sources && score_mode()!=0u {
        atomicStore(&dst[score_num(i)],0u);
        if score_mode()==3u {atomicStore(&dst[score_den(i)],0u);}
    }
}
@compute @workgroup_size(64)
fn raster_vjp(@builtin(global_invocation_id) gid:vec3<u32>) {
    let pixel=gid.x;if pixel>=p.count {return;}
    let w=src[0];let ts=src[2];let tx=src[3];
    let x=pixel%w;let y=pixel/w;
    let tile=(y/ts)*tx+x/ts;
    let begin=src[roff()+2u*tile];let count=src[roff()+2u*tile+1u];
    let cutoff=f(4u);let early=f(5u);
    let px=vec2<f32>(f32(x)+0.5,f32(y)+0.5);
    let micro = micro_bit(x, y);
    var T=1.0;var depth_acc=0.0;var last=begin;
    // Replay the production acceptance branches and find the last accepted
    // pair. Backward reconstructs T_before instead of keeping a per-pixel stack.
    for(var j=begin;j<begin+count;j++) {
        if src[15] != 0u && (src[soff() + 4u * j] & micro) == 0u { continue; }
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        let a=alpha(at,px).x;
        if a<=cutoff {atomicAdd(&dst[counters()+1u],1u);continue;}
        let next_T=T*(1.0-a);
        if next_T<=early {atomicAdd(&dst[counters()+2u],1u);break;}
        depth_acc+=f(at+3u)*a*T;T=next_T;last=j+1u;
    }
    accumulate(pixel, px, begin, last, T, depth_acc);
}
@compute @workgroup_size(64)
fn raster_vjp_saved(@builtin(global_invocation_id) gid:vec3<u32>) {
    let pixel=gid.x;if pixel>=p.count {return;}
    let w=src[0];let ts=src[2];let tx=src[3];
    let x=pixel%w;let y=pixel/w;
    let tile=(y/ts)*tx+x/ts;
    let begin=src[roff()+2u*tile];let count=src[roff()+2u*tile+1u];
    let at=4u*pixel;
    let flags=backward[at+2u];
    let last=flags&0x7fffffffu;
    let skipped=backward[at+3u];
    if last<begin||last>begin+count||skipped>count {invalid();return;}
    if skipped>0u {atomicAdd(&dst[counters()+1u],skipped);}
    if (flags&0x80000000u)!=0u {atomicAdd(&dst[counters()+2u],1u);}
    let px=vec2<f32>(f32(x)+0.5,f32(y)+0.5);
    accumulate(pixel, px, begin, last, bitcast<f32>(backward[at]), bitcast<f32>(backward[at+1u]));
}
fn accumulate(pixel:u32,px:vec2<f32>,begin:u32,last:u32,final_T:f32,depth_acc:f32) {
    atomicAdd(&dst[counters()+3u],1u);
    let cutoff=f(4u);
    var T=final_T;
    let go=src[12]+8u*pixel;let grgb=v3(go);let galpha=f(go+3u);let gdepth=f(go+4u);
    let weight=1.0-T;let denom=max(weight,1e-10);let gd=gdepth/denom;
    var gt=dot(grgb,v3(9u))-galpha;
    if weight>1e-10 {gt+=gdepth*depth_acc/(weight*weight);}
    var j=last;
    let micro = micro_bit(pixel % src[0], pixel / src[0]);
    loop {
        if j<=begin {break;}j--;
        if src[15] != 0u && (src[soff() + 4u * j] & micro) == 0u { continue; }
        let source=src[soff()+4u*j+2u];let at=16u+16u*source;
        let coverage=alpha(at,px);let a=coverage.x;
        if a<=cutoff {continue;}
        let before=T/(1.0-a);let vis=before*a;
        let dvis=dot(grgb,v3(at+10u))+gd*f(at+3u);
        let da=(dvis-gt)*before;
        let next_gt=gt*(1.0-a)+dvis*a;
        let out=16u*source;
        add_float(out,grgb.x*vis);add_float(out+1u,grgb.y*vis);add_float(out+2u,grgb.z*vis);
        add_float(out+9u,gd*vis);
        atomicAdd(&dst[out+12u],1u);atomicMax(&dst[out+13u],bitcast<u32>(vis));
        atomicAdd(&dst[counters()],1u);
        if coverage.y<0.999 {
            let cov=v3(at+6u);let det=cov.x*cov.z-cov.y*cov.y;
            let delta=vec2<f32>(f(at),f(at+1u))-px;
            let conic_delta=vec2<f32>(cov.z*delta.x-cov.y*delta.y,cov.x*delta.y-cov.y*delta.x)/det;
            let gsigma=-da*a;let gcenter=gsigma*conic_delta;
            add_float(out+3u,da*coverage.y/f(at+9u));
            add_float(out+4u,gcenter.x);add_float(out+5u,gcenter.y);
            add_float(out+6u,-0.5*gsigma*conic_delta.x*conic_delta.x);
            add_float(out+7u,-gsigma*conic_delta.x*conic_delta.y);
            add_float(out+8u,-0.5*gsigma*conic_delta.y*conic_delta.y);
            add_float(out+10u,abs(gcenter.x));add_float(out+11u,abs(gcenter.y));
        }
        T=before;gt=next_gt;
    }
}

struct TileGradient {
    rgb: vec3<f32>,
    opacity: f32,
    center: vec2<f32>,
    cov: vec3<f32>,
    depth: f32,
    center_abs: vec2<f32>,
    layers: u32,
    max_visibility: f32,
    score: f32,
    score_visibility: f32,
}

struct TileCandidate {
    pair: u32,
    center: vec2<f32>,
    cov: vec3<f32>,
    det: f32,
    opacity: f32,
    color_depth: vec4<f32>,
}

var<workgroup> tile_last: array<u32, 64>;
var<workgroup> tile_adjoint: array<vec4<f32>, 64>;
var<workgroup> tile_score_map: array<f32, 64>;
var<workgroup> tile_max: atomic<u32>;
var<workgroup> survivors: array<u32, 64>;
var<workgroup> selected: array<u32, 32>;
var<workgroup> selected_count: u32;

fn init_tile_pixel(index: u32, xy: vec2<u32>, begin: u32, end: u32) -> vec3<u32> {
    tile_last[index] = begin;
    if xy.x >= src[0] || xy.y >= src[1] { return vec3<u32>(0u); }
    let pixel = xy.y * src[0] + xy.x;
    let at = 4u * pixel;
    let flags = backward[at + 2u];
    let last = flags & 0x7fffffffu;
    let skipped = backward[at + 3u];
    if last < begin || last > end || skipped > end - begin {
        invalid();
        return vec3<u32>(0u);
    }
    tile_last[index] = last;
    if last > begin {
        let transmittance = bitcast<f32>(backward[at]);
        let depth = bitcast<f32>(backward[at + 1u]);
        let grad_offset = src[12] + 8u * pixel;
        let rgb = v3(grad_offset);
        let weight = 1.0 - transmittance;
        var grad_t = dot(rgb, v3(9u)) - f(grad_offset + 3u);
        let grad_depth = f(grad_offset + 4u);
        if weight > 1e-10 { grad_t += grad_depth * depth / (weight * weight); }
        tile_pixel[index] = vec2<f32>(transmittance, grad_t);
        tile_adjoint[index] = vec4<f32>(rgb, grad_depth / max(weight, 1e-10));
        if score_mode() != 0u {
            let score = f(grad_offset + 5u);
            if !finite(score) { invalid(); }
            tile_score_map[index] = score;
        }
    }
    return vec3<u32>(skipped, flags >> 31u, 1u);
}

fn sigma(conic: vec3<f32>, delta: vec2<f32>) -> f32 {
    return 0.5 * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y)
        - conic.y * delta.x * delta.y;
}

fn overlaps_tile(at: u32, origin: vec2<f32>, cutoff: f32) -> bool {
    let cov = v3(at + 6u);
    let product = cov.x * cov.z;
    let det = product - cov.y * cov.y;
    if !finite(det) || det <= 0.01 * product || det <= 0.0
        || cov.x <= 0.0 || cov.z <= 0.0 {
        return true;
    }
    let conic = cov.zyx / det;
    let lower = origin - vec2<f32>(f(at), f(at + 1u));
    let upper = lower + vec2<f32>(8.0);
    let extent = max(abs(lower), abs(upper));
    let bound = max(conic.x, conic.z) * dot(extent, extent);
    if !finite(bound) || bound > 1e30 { return true; }
    if all(lower <= vec2<f32>(0.0)) && all(upper >= vec2<f32>(0.0)) { return true; }
    let on_x = clamp(vec2<f32>(lower.x, upper.x) * (conic.y / conic.z),
        vec2<f32>(lower.y), vec2<f32>(upper.y));
    let on_y = clamp(vec2<f32>(lower.y, upper.y) * (conic.y / conic.x),
        vec2<f32>(lower.x), vec2<f32>(upper.x));
    let minimum = min(
        min(sigma(conic, vec2<f32>(lower.x, on_x.x)), sigma(conic, vec2<f32>(upper.x, on_x.y))),
        min(sigma(conic, vec2<f32>(on_y.x, lower.y)), sigma(conic, vec2<f32>(on_y.y, upper.y))),
    );
    return !finite(minimum) || f(at + 9u) * exp(-minimum) >= cutoff * 0.999;
}

fn tile_step(index: u32, origin: vec2<u32>, candidate: TileCandidate, cutoff: f32,
    grad: ptr<function, TileGradient>, carried: ptr<function, vec2<f32>>, use_carried: bool) {
    if candidate.pair >= tile_last[index] { return; }
    let px = vec2<f32>(origin + vec2<u32>(index % 8u, index / 8u)) + vec2<f32>(0.5);
    let delta = candidate.center - px;
    let cov = candidate.cov;
    let det = candidate.det;
    let opacity = candidate.opacity;
    let color_depth = candidate.color_depth;
    let power = 0.5 * ((cov.z / det) * delta.x * delta.x + (cov.x / det) * delta.y * delta.y)
        - (cov.y / det) * delta.x * delta.y;
    if !finite(det) || det <= 0.0 || !finite(power) { invalid(); return; }
    if power < 0.0 { return; }
    let raw = opacity * exp(-power);
    if !finite(raw) { invalid(); return; }
    let alpha = min(raw, 0.999);
    if alpha <= cutoff { return; }

    var state: vec2<f32>;
    if use_carried { state = *carried; }
    else { state = tile_pixel[index]; }
    let adjoint = tile_adjoint[index];
    let before = state.x / (1.0 - alpha);
    let visibility = before * alpha;
    let dvisibility = dot(adjoint.xyz, color_depth.xyz) + adjoint.w * color_depth.w;
    let dalpha = (dvisibility - state.y) * before;
    let next = vec2<f32>(before, state.y * (1.0 - alpha) + dvisibility * alpha);
    if use_carried { *carried = next; }
    else { tile_pixel[index] = next; }
    (*grad).rgb += adjoint.xyz * visibility;
    (*grad).depth += adjoint.w * visibility;
    (*grad).layers++;
    (*grad).max_visibility = max((*grad).max_visibility, visibility);
    if score_mode() != 0u {
        let score = tile_score_map[index] * visibility;
        if score_mode() == 1u {
            (*grad).score = max((*grad).score, score);
        } else {
            (*grad).score += score;
            if score_mode() == 3u { (*grad).score_visibility += visibility; }
        }
    }
    if raw < 0.999 {
        let conic_delta = vec2<f32>(cov.z * delta.x - cov.y * delta.y,
            cov.x * delta.y - cov.y * delta.x) / det;
        let gsigma = -dalpha * alpha;
        let center = gsigma * conic_delta;
        (*grad).opacity += dalpha * raw / opacity;
        (*grad).center += center;
        (*grad).cov += vec3<f32>(-0.5 * gsigma * conic_delta.x * conic_delta.x,
            -gsigma * conic_delta.x * conic_delta.y, -0.5 * gsigma * conic_delta.y * conic_delta.y);
        (*grad).center_abs += abs(center);
    }
}

fn write_tile_gradient(source: u32, grad: TileGradient) {
    let slot = gradient_slot(source);
    if COMPACT_GRADIENTS && slot >= gradient_rows() { invalid(); return; }
    let out = 16u * slot;
    add_float(out, grad.rgb.x);
    add_float(out + 1u, grad.rgb.y);
    add_float(out + 2u, grad.rgb.z);
    add_float(out + 3u, grad.opacity);
    add_float(out + 4u, grad.center.x);
    add_float(out + 5u, grad.center.y);
    add_float(out + 6u, grad.cov.x);
    add_float(out + 7u, grad.cov.y);
    add_float(out + 8u, grad.cov.z);
    add_float(out + 9u, grad.depth);
    add_float(out + 10u, grad.center_abs.x);
    add_float(out + 11u, grad.center_abs.y);
    atomicAdd(&dst[out + 12u], grad.layers);
    atomicMax(&dst[out + 13u], bitcast<u32>(grad.max_visibility));
    if score_mode() == 1u {
        if !finite(grad.score) { invalid(); }
        else { atomicMax(&dst[score_num(source)], bitcast<u32>(grad.score)); }
    } else if score_mode() != 0u {
        add_float(score_num(source), grad.score);
        if score_mode() == 3u { add_float(score_den(source), grad.score_visibility); }
    }
}

fn compact_tile_portable(lane: u32, batch: u32, count: u32, keep: u32) {
    selected[lane] = keep;
    workgroupBarrier();
    if lane == 0u {
        var filled = count;
        for (var index = 0u; index < batch; index++) {
            if selected[index] != 0u {
                survivors[filled] = selected[index] - 1u;
                filled++;
            }
        }
        selected_count = filled;
    }
}

fn sweep_tile_portable(lane: u32, batch: u32, origin: vec2<u32>, candidate: TileCandidate,
    cutoff: f32, grad: ptr<function, TileGradient>) {
    var unused_state: vec2<f32>;
    for (var diagonal = 0u; diagonal < batch + 63u; diagonal++) {
        if lane < batch && diagonal >= lane && diagonal - lane < 64u {
            tile_step(diagonal - lane, origin, candidate, cutoff, grad, &unused_state, false);
        }
        workgroupBarrier();
    }
}

fn raster_vjp_tile_impl(group: vec3<u32>, lane: u32, use_subgroup: bool) {
    let columns = (src[0] + 7u) / 8u;
    let origin = 8u * vec2<u32>(group.x % columns, group.x / columns);
    let tile = (origin.y / src[2]) * src[3] + origin.x / src[2];
    let micro = micro_bit(origin.x, origin.y);
    let begin = src[roff() + 2u * tile];
    let end = begin + src[roff() + 2u * tile + 1u];
    let cutoff = f(4u);
    let pixel_offset = vec2<u32>(lane % 8u, lane / 8u);
    let stats = init_tile_pixel(lane, origin + pixel_offset, begin, end)
        + init_tile_pixel(lane + 32u, origin + pixel_offset + vec2<u32>(0u, 4u), begin, end);
    atomicMax(&tile_max, max(tile_last[lane], tile_last[lane + 32u]));
    workgroupBarrier();
    if lane == 0u { selected_count = atomicLoad(&tile_max); }
    var scan = workgroupUniformLoad(&selected_count);
    var count = 0u;
    var layers = 0u;
    var writebacks = 0u;
    var examined = 0u;
    var retained = 0u;
    var state_offset = 0u;
    loop {
        if scan <= begin && count == 0u { break; }
        if scan > begin && count < 32u {
            let batch = min(32u, scan - begin);
            var keep = 0u;
            if lane < batch {
                let pair = scan - lane - 1u;
                let source = src[soff() + 4u * pair + 2u];
                if src[15] != 0u {
                    if (src[soff() + 4u * pair] & micro) != 0u { keep = pair + 1u; }
                } else if overlaps_tile(16u + 16u * source, vec2<f32>(origin), cutoff) {
                    keep = pair + 1u;
                }
            }
            compact_tile_candidates(lane, batch, count, keep, use_subgroup);
            examined += batch;
            scan -= batch;
            count = workgroupUniformLoad(&selected_count);
        }
        if count >= 32u || (scan == begin && count > 0u) {
            let batch = min(count, 32u);
            var source = 0u;
            var candidate: TileCandidate;
            if lane < batch {
                let pair = survivors[lane];
                source = src[soff() + 4u * pair + 2u];
                let at = 16u + 16u * source;
                let cov = v3(at + 6u);
                let det = cov.x * cov.z - cov.y * cov.y;
                candidate = TileCandidate(pair, vec2<f32>(f(at), f(at + 1u)), cov, det,
                    f(at + 9u), vec4<f32>(v3(at + 10u), f(at + 3u)));
            }
            var grad: TileGradient;
            state_offset = sweep_tile_candidates(lane, batch, origin, candidate, cutoff, &grad,
                state_offset, use_subgroup);
            if grad.layers != 0u {
                write_tile_gradient(source, grad);
                layers += grad.layers;
                writebacks++;
            }
            retained += batch;
            count -= batch;
            if lane < count { survivors[lane] = survivors[lane + 32u]; }
            workgroupBarrier();
        }
    }
    selected[lane] = layers;
    tile_last[lane] = stats.x;
    tile_last[lane + 32u] = stats.y;
    survivors[lane] = stats.z;
    survivors[lane + 32u] = writebacks;
    workgroupBarrier();
    if lane == 0u {
        var totals = vec4<u32>(0u);
        var rows = 0u;
        for (var index = 0u; index < 32u; index++) {
            totals += vec4<u32>(selected[index], tile_last[index], tile_last[index + 32u], survivors[index]);
            rows += survivors[index + 32u];
        }
        let base = counters();
        if totals.x != 0u { atomicAdd(&dst[base], totals.x); }
        if totals.y != 0u { atomicAdd(&dst[base + 1u], totals.y); }
        if totals.z != 0u { atomicAdd(&dst[base + 2u], totals.z); }
        if totals.w != 0u { atomicAdd(&dst[base + 3u], totals.w); }
        if (p.diagnostics & 1u) != 0u {
            atomicAdd(&dst[base + 5u], rows);
            atomicAdd(&dst[base + 6u], examined);
            atomicAdd(&dst[base + 7u], retained);
        }
    }
}

fn compact_tile_candidates(lane: u32, batch: u32, count: u32, keep: u32, _use_subgroup: bool) {
    compact_tile_portable(lane, batch, count, keep);
}

var<workgroup> tile_pixel: array<vec2<f32>, 64>;

fn sweep_tile_candidates(lane: u32, batch: u32, origin: vec2<u32>, candidate: TileCandidate,
    cutoff: f32, grad: ptr<function, TileGradient>, state_offset: u32, _use_subgroup: bool) -> u32 {
    sweep_tile_portable(lane, batch, origin, candidate, cutoff, grad);
    return state_offset;
}

@compute @workgroup_size(32)
fn raster_vjp_tile(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    raster_vjp_tile_impl(group, lane, false);
}
