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

// One word per 32 depth-ordered rows. Parallel writes preserve that order
// without a global append counter, sorting pass, or CPU candidate readback.
@compute @workgroup_size(64)
fn bounds(@builtin(global_invocation_id) id: vec3u) {
    let start = id.x * 32u;
    if start >= region.count { return; }
    let lo = vec2f(region.origin) + 0.5;
    let hi = vec2f(region.origin + region.extent) - 0.5;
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
    candidates[id.x] = mask;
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
            let b = 9u*i;
            let d = pixel - vec2f(splats[b], splats[b+1u]);
            let q = conic(b);
            let sigma = 0.5*dot(d*d,q.xz) + d.x*d.y*q.y;
            let a = min(0.999, splats[b+5u]*exp(-sigma));
            if sigma >= 0. && a >= 1./255. {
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
