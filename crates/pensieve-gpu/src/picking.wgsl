// The projection is the exact nine-lane Brush project_visible layout.
// All geometry is in full viewport pixels, even for a one-pixel query.
struct Region {
    origin: vec2u,
    extent: vec2u,
    slots: u32,
    count: u32,
}
struct Identity {
    asset_lo: u32, asset_hi: u32,
    instance_lo: u32, instance_hi: u32,
    point_lo: u32, point_hi: u32,
    depth: f32,
}
struct Hit {
    id: Identity,
    // T and T*alpha are nonnegative. Their sign bits carry separate flags
    // without growing the 36-byte record, even when both values underflow.
    occupied_and_t: u32,
    cutoff_and_contribution: u32,
}

@group(0) @binding(0) var<storage, read> splats: array<f32>;
@group(0) @binding(1) var<uniform> region: Region;
@group(0) @binding(2) var<storage, read_write> candidates: array<u32>;
@group(0) @binding(3) var<storage, read> identities: array<Identity>;
@group(0) @binding(4) var<storage, read_write> hits: array<Hit>;

fn conic(b: u32) -> vec3f {
    return vec3f(splats[b+2u], splats[b+3u], splats[b+4u]);
}

fn sample_alpha(i: u32, pixel: vec2f) -> f32 {
    let b = 9u*i;
    let d = pixel - vec2f(splats[b], splats[b+1u]);
    let q = conic(b);
    let sigma = 0.5*dot(d*d,q.xz) + d.x*d.y*q.y;
    let a = min(0.999, splats[b+5u]*exp(-sigma));
    return select(0., a, sigma >= 0.);
}

// One word per 32 depth-ordered rows. Parallel writes preserve that order
// without a global append counter, sorting pass, or CPU candidate readback.
@compute @workgroup_size(64)
fn bounds(@builtin(global_invocation_id) id: vec3u) {
    let start = id.x * 32u;
    if start >= region.count { return; }
    // Picking dispatches a single region. The display dispatches a 16x16
    // grid of regions with the same conservative coverage test.
    let tile = vec2u(id.y % 16u, id.y / 16u);
    let origin = region.origin + tile * region.extent;
    let lo = vec2f(origin) + 0.5;
    let hi = vec2f(origin + region.extent) - 0.5;
    var mask = 0u;
    for (var i = start; i < min(start + 32u, region.count); i++) {
        let b = 9u*i;
        let center = vec2f(splats[b], splats[b+1u]);
        let q = conic(b);
        let opacity = splats[b+5u];
        let det = q.x*q.z - q.y*q.y;
        // Same conservative ellipse support as viewer.wgsl. An off-screen
        // center can still contribute at the edge of the image.
        if det > 0. && opacity >= 1./255. {
            let radius = ceil(sqrt(2.*log(255.*opacity)*q.zx/det)) + 1.;
            if all(center + radius >= lo) && all(center - radius <= hi) {
                mask |= 1u << (i-start);
            }
        }
    }
    candidates[id.y * ((region.count + 31u) / 32u) + id.x] = mask;
}

@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= region.extent) { return; }
    let pixel = vec2f(region.origin + id.xy) + 0.5;
    let first = (id.y * region.extent.x + id.x) * region.slots;
    var n = 0u;
    var t = 1.;
    for (var word = 0u; word < arrayLength(&candidates); word++) {
        var mask = candidates[word];
        while mask != 0u {
            let i = word * 32u + countTrailingZeros(mask);
            mask &= mask - 1u;
            let a = sample_alpha(i, pixel);
            if a >= 1./255. {
                // Brush stops before the crossing sample. Mark it and all
                // later samples, but keep traversing for Through.
                let next_t = t * (1. - a);
                let cutoff = select(0u, 0x80000000u, next_t <= 1.e-4);
                hits[first+n] = Hit(identities[i], bitcast<u32>(t) | 0x80000000u,
                                    bitcast<u32>(t*a) | cutoff);
                n++;
                if n == region.slots { return; }
                t = next_t;
            }
        }
    }
}

// Each sparse cell spans every projected center assigned to that pixel,
// sorted by increasing depth and stable ID. No K or frame-area budget.
struct RectangleCells {
    dominant: u32,
    threshold: f32,
    count: u32,
    brush: u32,
    cells: array<vec4u>,
}
@group(0) @binding(5) var<storage, read> bins: RectangleCells;
@group(0) @binding(6) var<storage, read_write> winners: array<atomic<u32>>;

@compute @workgroup_size(64)
fn rectangle(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let index = id.y * groups.x * 64u + id.x;
    if index >= bins.count { return; }
    let cell = bins.cells[index];
    let pixel = vec2f(cell.xy) + 0.5;
    var t = 1.;
    var best = 0.;
    var winner = cell.w;
    for (var i = cell.z; i < cell.w; i++) {
        let a = sample_alpha(i, pixel);
        if a < 1./255. { continue; }
        let next_t = t * (1. - a);
        if next_t <= 1.e-4 { break; }
        let contribution = t * a;
        // Strict comparison preserves the earlier depth/ID on ties.
        var eligible = true;
        if bins.brush != 0u {
            let bits = bins.cells[bins.count + i / 128u];
            eligible = (bits[(i / 32u) % 4u] & (1u << (i % 32u))) != 0u;
        }
        if eligible && contribution >= bins.threshold && contribution > best {
            winner = i;
            best = contribution;
            if bins.dominant == 0u { break; }
        }
        t = next_t;
    }
    if bins.brush != 0u {
        atomicStore(&winners[index], winner);
    } else if winner < cell.w {
        atomicOr(&winners[winner / 32u], 1u << (winner % 32u));
    }
}

// Polygon membership is shared with pensieve-viewport's CPU reference. The
// boundary is inclusive and the crossing test is half-open, which makes
// horizontal edges, vertices and repeated closure points deterministic.
struct LassoPolygon {
    count: u32,
    _padding: u32,
    vertices: array<vec2f>,
}
@group(0) @binding(7) var<storage, read> lasso_polygon: LassoPolygon;

fn lasso_contains(point: vec2f) -> bool {
    var inside = false;
    let count = lasso_polygon.count;
    for (var i = 0u; i < count; i++) {
        let j = (i + count - 1u) % count;
        let first = lasso_polygon.vertices[i];
        let second = lasso_polygon.vertices[j];
        let forward = (first.y < second.y)
            || (first.y == second.y && first.x <= second.x);
        let a = select(second, first, forward);
        let b = select(first, second, forward);
        let cross = (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
        let within = point.x >= min(a.x, b.x) && point.x <= max(a.x, b.x)
            && point.y >= min(a.y, b.y) && point.y <= max(a.y, b.y);
        if cross == 0. && within { return true; }
        if a.y <= point.y && point.y < b.y {
            let x = a.x + (point.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if point.x < x { inside = !inside; }
        }
    }
    return inside;
}

struct LassoCells {
    dominant: u32,
    through: u32,
    threshold: f32,
    _padding: u32,
    cells: array<vec4u>,
}
@group(0) @binding(5) var<storage, read> lasso_bins: LassoCells;
@group(0) @binding(6) var<storage, read_write> lasso_winners: array<atomic<u32>>;

@compute @workgroup_size(64)
fn lasso(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let index = id.y * groups.x * 64u + id.x;
    if index >= arrayLength(&lasso_bins.cells) { return; }
    let cell = lasso_bins.cells[index];
    var t = 1.;
    var best = 0.;
    var winner = cell.w;
    for (var i = cell.z; i < cell.w; i++) {
        let b = 9u * i;
        let in_polygon = lasso_contains(vec2f(splats[b], splats[b + 1u]));
        if lasso_bins.through != 0u {
            if in_polygon {
                atomicOr(&lasso_winners[i / 32u], 1u << (i % 32u));
            }
            continue;
        }
        let a = sample_alpha(i, vec2f(cell.xy) + 0.5);
        if a < 1. / 255. { continue; }
        let next_t = t * (1. - a);
        if next_t <= 1.e-4 { break; }
        let contribution = t * a;
        if in_polygon && contribution >= lasso_bins.threshold && contribution > best {
            winner = i;
            best = contribution;
            if lasso_bins.dominant == 0u { break; }
        }
        t = next_t;
    }
    if winner < cell.w {
        atomicOr(&lasso_winners[winner / 32u], 1u << (winner % 32u));
    }
}

@vertex fn screen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(array(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3))[i], 0., 1.);
}

// Same front-to-back traversal as composite, without the click slot limit.
// Keep T in FP32 until the final RGBA8 write, including on dense stacks.
@fragment fn scene(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let tile = vec2u(pos.xy) / region.extent;
    let words = (region.count + 31u) / 32u;
    let start = (tile.y * 16u + tile.x) * words;
    var rgb = vec3f(0.);
    var t = 1.;
    for (var word = 0u; word < words; word++) {
        var mask = candidates[start + word];
        while mask != 0u {
            let i = word * 32u + countTrailingZeros(mask);
            mask &= mask - 1u;
            let a = sample_alpha(i, pos.xy);
            if a >= 1./255. {
                let next_t = t * (1. - a);
                if next_t <= 1.e-4 { return vec4f(rgb, 1.-t); }
                let b = 9u * i;
                let color = vec3f(splats[b+6u], splats[b+7u], splats[b+8u]);
                rgb += (t * a) * clamp(color, vec3f(0), vec3f(1));
                t = next_t;
            }
        }
    }
    return vec4f(rgb, 1.-t);
}
