// spirula-shader: compositing version: 1
// Bind layout v1: uniform Params(16B) + storage read + storage read_write.
// Input: header16, projected records 16*N, sorted pairs 4*P, tile ranges 2*T.
// Projected: xy, unused, ray_z, unused×2, cov×3, opacity, rgb×3, pad×3.
// Output: 8 u32/pixel = rgb×3, T, expected, median, pad×2 (f32 bitcasts).
// Matches RasterizationEval3DFwd_kernel.cuh:145-322 (non-distortion).

struct Params { count: u32, sources: u32, pairs: u32, tiles: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> projected: array<u32>;
@group(0) @binding(3) var<storage, read_write> backward: array<u32>;

fn poff() -> u32 { return 16u; }
fn soff() -> u32 { return poff() + 16u * p.sources; }
fn roff() -> u32 { return soff() + 4u * p.pairs; }

fn finite(v: f32) -> bool { return abs(v) <= 3.402823466e38; }

fn micro_mask(tile: u32, source: u32) -> u32 {
    let columns = dst[3];
    let origin = 2u * vec2<u32>(tile % columns, tile / columns);
    let record = 17u * source;
    let mean = bitcast<vec2<f32>>(vec2<u32>(projected[record], projected[record + 1u]));
    let radius = bitcast<vec2<f32>>(vec2<u32>(projected[record + 4u], projected[record + 5u]));
    let cov = bitcast<vec3<f32>>(vec3<u32>(projected[record + 6u], projected[record + 7u], projected[record + 8u]));
    let extent = vec2<f32>(f32(dst[0]), f32(dst[1]));
    let grid = vec2<u32>(ceil(extent / 8.0));
    let first = min(vec2<u32>(floor((max(mean - radius, vec2<f32>(0.0)) + 0.5) / 8.0)), grid);
    let end = min(vec2<u32>(ceil((min(mean + radius, extent) + 0.5) / 8.0)), grid);
    let ellipse = ellipse_support(cov, bitcast<f32>(projected[record + 9u]), bitcast<f32>(dst[4]));
    var mask = 0u;
    let clipped = vec2<u32>(max(origin.x, first.x), min(origin.x + 2u, end.x));
    if clipped.x >= clipped.y { return mask; }
    for (var row = max(origin.y, first.y); row < min(origin.y + 2u, end.y); row++) {
        var span = clipped;
        if ellipse.w > 0.0 { span = ellipse_columns(ellipse, mean, row, clipped, 8.0); }
        for (var column = span.x; column < span.y; column++) {
            mask |= 1u << (2u * (row - origin.y) + column - origin.x);
        }
    }
    return mask;
}

@compute @workgroup_size(64)
fn pack_resident(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = gid.y * grid.x * 64u + gid.x;
    if index < p.sources {
        let record = index * 17u;
        let packed = poff() + index * 16u;
        for (var word = 0u; word < 10u; word++) {
            dst[packed + word] = select(0u, projected[record + word], projected[record + 15u] == 1u);
        }
    }
    if index < p.pairs {
        let key = 8u + 4u * index;
        let pair = soff() + 4u * index;
        let source = src[key + 2u];
        var tile_or_mask = src[key];
        if dst[15] != 0u { tile_or_mask = micro_mask(tile_or_mask, source); }
        dst[pair] = tile_or_mask;
        dst[pair + 1u] = src[key + 1u];
        dst[pair + 2u] = source;
        dst[pair + 3u] = src[key + 3u];
    }
    if index < p.tiles {
        let range = 8u + 4u * p.pairs + 16u * ((p.pairs + 63u) / 64u) + 2u * index;
        dst[roff() + 2u * index] = src[range];
        dst[roff() + 2u * index + 1u] = src[range + 1u];
    }
}

@compute @workgroup_size(64)
fn pack_resident_colors(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index < p.sources {
        let packed = poff() + 16u * index + 10u;
        for (var channel = 0u; channel < 3u; channel++) {
            dst[packed + channel] = src[3u * index + channel];
        }
    }
}

@compute @workgroup_size(64)
fn composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    composite_pixel(gid.x, false);
}

@compute @workgroup_size(64)
fn composite_saved(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= src[0] * src[1] { return; }
    save_state(i, composite_pixel(i, true));
}

fn save_state(i: u32, state: vec4<u32>) {
    let at = 4u * i;
    backward[at] = state.x;
    backward[at + 1u] = state.y;
    backward[at + 2u] = state.z;
    backward[at + 3u] = state.w;
}

struct Fragment {
    mean: vec2<f32>,
    ray_z: f32,
    opacity: f32,
    cov: vec3<f32>,
    color: vec3<f32>,
}

struct PixelState {
    rgb: vec3<f32>,
    T: f32,
    depth_acc: f32,
    median: f32,
    median_prev_z: f32,
    median_prev_T: f32,
    done: bool,
    status: u32,
    last: u32,
    skipped: u32,
}

fn load_fragment(source: u32) -> Fragment {
    let at = poff() + source * 16u;
    return Fragment(
        vec2<f32>(bitcast<f32>(src[at]), bitcast<f32>(src[at + 1u])),
        bitcast<f32>(src[at + 3u]),
        bitcast<f32>(src[at + 9u]),
        vec3<f32>(bitcast<f32>(src[at + 6u]), bitcast<f32>(src[at + 7u]), bitcast<f32>(src[at + 8u])),
        vec3<f32>(bitcast<f32>(src[at + 10u]), bitcast<f32>(src[at + 11u]), bitcast<f32>(src[at + 12u])),
    );
}

var<workgroup> fragment_batch: array<Fragment, 64>;
var<workgroup> fragment_hits: array<u32, 64>;
var<workgroup> fragment_range: vec2<u32>;

@compute @workgroup_size(64)
fn composite_saved_macro(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let width = src[0];
    let columns = (width + 7u) / 8u;
    let origin = vec2<u32>(group.x % columns, group.x / columns);
    let xy = 8u * origin + vec2<u32>(lane % 8u, lane / 8u);
    let pixel = vec2<f32>(xy) + vec2<f32>(0.5);
    let inside = xy.x < width && xy.y < src[1];
    let micro = 1u << ((origin.y % 2u) * 2u + origin.x % 2u);
    if lane == 0u {
        let tile = (origin.y / 2u) * src[3] + origin.x / 2u;
        let offset = roff() + 2u * tile;
        fragment_range = vec2<u32>(src[offset], src[offset + 1u]);
    }
    let range = workgroupUniformLoad(&fragment_range);
    let cutoff = bitcast<f32>(src[4]);
    let early = bitcast<f32>(src[5]);
    var state = initial_pixel(range.x);
    for (var base = 0u; base < range.y; base += 64u) {
        let count = min(64u, range.y - base);
        let start = range.x + base;
        fragment_hits[lane] = 0u;
        if lane < count {
            let pair = soff() + 4u * (start + lane);
            if (src[pair] & micro) != 0u {
                fragment_batch[lane] = load_fragment(src[pair + 2u]);
                fragment_hits[lane] = 1u;
            }
        }
        workgroupBarrier();
        if inside {
            for (var index = 0u; index < count; index++) {
                if fragment_hits[index] != 0u {
                    composite_fragment(&state, fragment_batch[index], pixel, cutoff, early, true, start + index);
                }
            }
        }
        workgroupBarrier();
    }
    if inside {
        let i = xy.y * width + xy.x;
        save_state(i, write_pixel(i, state));
    }
}

fn composite_pixel(i: u32, save_backward: bool) -> vec4<u32> {
    let w = src[0];
    let h = src[1];
    if i >= w * h { return vec4<u32>(0u); }
    let ts = src[2];
    let tx = src[3];
    let cutoff = bitcast<f32>(src[4]);
    let early = bitcast<f32>(src[5]);
    let validate_coverage_tail = src[14] != 0u;
    let x = i % w;
    let y = i / w;
    let tile = (y / ts) * tx + x / ts;
    let start = src[roff() + 2u * tile];
    let count = src[roff() + 2u * tile + 1u];
    let micro = 1u << ((y / 8u % 2u) * 2u + x / 8u % 2u);
    let masked = src[15] != 0u;

    let pixel = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
    var state = initial_pixel(start);

    for (var j = 0u; j < count; j++) {
        if state.done && !validate_coverage_tail { break; }
        let pair = soff() + 4u * (start + j);
        if masked && (src[pair] & micro) == 0u { continue; }
        composite_fragment(&state, load_fragment(src[pair + 2u]), pixel, cutoff, early, save_backward, start + j);
    }
    return write_pixel(i, state);
}

fn initial_pixel(start: u32) -> PixelState {
    return PixelState(vec3<f32>(0.0), 1.0, 0.0, 0.0, 0.0, 1.0, false, 0u, start, 0u);
}

fn composite_fragment(state: ptr<function, PixelState>, fragment: Fragment, pixel: vec2<f32>,
    cutoff: f32, early: f32, save_backward: bool, pair: u32) {
    let color = fragment.color;
    if !finite(color.x) || !finite(color.y) || !finite(color.z) {
        (*state).status = 1u;
        return;
    }
    let cov = fragment.cov;
    let ray_z = fragment.ray_z;
    let det = cov.x * cov.z - cov.y * cov.y;
    let delta = fragment.mean - pixel;
    let sigma = 0.5 * ((cov.z / det) * delta.x * delta.x + (cov.x / det) * delta.y * delta.y)
        - (cov.y / det) * delta.x * delta.y;
    if !finite(det) || det <= 0.0 || !finite(sigma) || !finite(ray_z) || ray_z <= 0.0 {
        (*state).status = 1u;
        return;
    }
    if sigma < 0.0 {
        if save_backward && !(*state).done { (*state).skipped++; }
        return;
    }
    let alpha = min(0.999, fragment.opacity * exp(-sigma));
    if !finite(alpha) {
        (*state).status = 1u;
        return;
    }
    if (*state).done { return; }
    if alpha <= cutoff {
        if save_backward { (*state).skipped++; }
        return;
    }

    let next_T = (*state).T * (1.0 - alpha);
    if !finite(next_T) {
        (*state).status = 1u;
        return;
    }
    // Median before early-out; strict next_T < 0.5.
    if (*state).median_prev_T >= 0.5 && next_T < 0.5 {
        let before = log((*state).median_prev_T);
        let after = log(next_T);
        let difference = after - before;
        var fraction = 0.0;
        if abs(difference) > 1e-20 { fraction = (-0.6931471805599453 - before) / difference; }
        (*state).median = (*state).median_prev_z + (ray_z - (*state).median_prev_z) * fraction;
    }
    (*state).median_prev_T = next_T;
    (*state).median_prev_z = ray_z;

    // Accumulate only if next_T > early_out; else done without this splat.
    if next_T > early {
        let vis = alpha * (*state).T;
        (*state).rgb += color * vis;
        (*state).depth_acc += ray_z * vis;
        (*state).T = next_T;
        if save_backward { (*state).last = pair + 1u; }
    } else {
        (*state).done = true;
    }
}

fn write_pixel(i: u32, state: PixelState) -> vec4<u32> {
    let bg = vec3<f32>(bitcast<f32>(src[9]), bitcast<f32>(src[10]), bitcast<f32>(src[11]));
    // Unconditional C++ :315-322 — no weight==0 clear shortcut.
    let expected = state.depth_acc / max(1.0 - state.T, 1e-10);
    let out_rgb = state.rgb + state.T * bg;
    let invalid = !finite(out_rgb.x) || !finite(out_rgb.y) || !finite(out_rgb.z)
        || !finite(state.T) || !finite(expected) || !finite(state.median)
        || state.T < 0.0 || state.T > 1.0 || expected < 0.0 || state.median < 0.0;
    let base = 8u * i;
    // Always write every pixel (including clears / uncovered). Host decode
    // rejects status != 0; success never relies on zero-init buffers.
    dst[base] = bitcast<u32>(out_rgb.x);
    dst[base + 1u] = bitcast<u32>(out_rgb.y);
    dst[base + 2u] = bitcast<u32>(out_rgb.z);
    dst[base + 3u] = bitcast<u32>(state.T);
    dst[base + 4u] = bitcast<u32>(expected);
    dst[base + 5u] = bitcast<u32>(state.median);
    dst[base + 6u] = state.status | u32(invalid);
    dst[base + 7u] = 0u;
    return vec4<u32>(
        bitcast<u32>(state.T),
        bitcast<u32>(state.depth_acc),
        state.last | select(0u, 0x80000000u, state.done),
        state.skipped,
    );
}
