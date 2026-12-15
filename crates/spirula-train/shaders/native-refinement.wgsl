// spirula-shader: native-refinement version: 1
// State row: score, observations, oversize, max weight, opacity, dead flag.
// The trailing word holds accumulation errors (bits 0,1) and next-step risk (bit 2).
struct Params {
    rows: u32, capacity: u32, flags: u32, dead_after: u32,
    decay: f32, min_opacity: f32, max_screen_size: f32, power: f32,
    amount: u32, mode: u32, factor: f32, blend: f32,
    dimension: u32, scale_lr: f32, opacity_lr: f32, hardness: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> destination: array<u32>;
@group(0) @binding(2) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> extra: array<u32>;
@group(0) @binding(4) var<storage, read> before: array<u32>;
@group(0) @binding(5) var<storage, read> raster: array<u32>;

const STATE_WORDS: u32 = 6u;
const DEAD_BLOCK: u32 = 256u;

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn sigmoid(value: f32) -> f32 {
    return 1.0 / (1.0 + exp(-value));
}

// Lower bound after one native-update Adam step for any finite gradient.
// With positive age, 1/bc1 <= 10 and bc2 <= 1. The old moment contributes
// at most (0.9/sqrt(0.999))*|m|/(sqrt(v)+eps), the gradient at most
// 0.1/sqrt(0.001). Round both bounds outward, including FTZ near eps.
fn next_lower_bound(field: u32, lr: f32) -> f32 {
    let value = bitcast<f32>(extra[field]);
    let m = bitcast<f32>(extra[field + 22u]);
    let v = bitcast<f32>(extra[field + 33u]);
    if !finite(value) || !finite(m) || !finite(v) || v < 0.0 { return -1e30; }
    let change = 12.0 * lr * (abs(m) / (sqrt(v) + 1e-15) + 4.0);
    if !finite(change) { return -1e30; }
    return value - change - 0.01;
}

fn survives_next_step(model: u32, visits: u32) -> bool {
    if p.dead_after != 0u && (visits >> 16u) + 1u >= p.dead_after { return false; }
    let alpha = next_lower_bound(model + 10u, p.opacity_lr);
    // Stay clear of exp overflow and sigmoid underflow even for a zero cutoff.
    if alpha <= -70.0 || sigmoid(alpha) <= 1.01 * p.min_opacity { return false; }
    let scale = max(max(next_lower_bound(model + 7u, p.scale_lr),
                        next_lower_bound(model + 8u, p.scale_lr)),
                        next_lower_bound(model + 9u, p.scale_lr));
    return scale - log(p.hardness) > -40.0;
}

fn score_power(value: f32, exponent: f32) -> f32 {
    if exponent == 0.0 { return 1.0; }
    if exponent == 1.0 || value == 0.0 { return value; }
    return pow(value, exponent);
}

@compute @workgroup_size(64)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= p.rows { return; }
    let at = row * STATE_WORDS;
    let model = row * 48u;
    let opacity = bitcast<f32>(extra[model + 10u]);
    let radius = bitcast<f32>(extra[model + 44u]);
    let visits = extra[model + 46u];
    let before_opacity = row * select(48u, 4u * p.dimension + 4u, (p.flags & 2u) != 0u) + 10u;
    let stride = select(2u, 8u, (p.flags & 4u) != 0u);
    let raster_score = bitcast<f32>(raster[row * stride]);
    let raster_max = bitcast<f32>(raster[row * stride + select(1u, 2u, stride == 8u)]);
    var score = 0.0;
    var observations = 0.0;
    var oversize = 0.0;
    var max_weight = sigmoid(bitcast<f32>(before[before_opacity]));
    if (p.flags & 1u) != 0u {
        score = bitcast<f32>(source[at]);
        observations = bitcast<f32>(source[at + 1u]);
        oversize = bitcast<f32>(source[at + 2u]);
        max_weight = bitcast<f32>(source[at + 3u]);
    }
    max_weight = max(max_weight * p.decay, raster_max);
    if radius > p.max_screen_size {
        oversize += log2(radius / p.max_screen_size);
    }
    if radius > 0.0 && raster_score != 0.0 {
        let weight = score_power(abs(raster_score), p.power);
        if !finite(weight) { atomicOr(&status[p.capacity * STATE_WORDS], 1u); }
        switch p.mode {
            case 1u: {
                score = max(score, weight);
                observations = max(1.0, observations);
            }
            case 2u: {
                score = exp((log(max(score, 1e-30)) * observations + log(max(weight, 1e-30))) / (observations + 1.0));
                observations += 1.0;
            }
            default: {
                score = (score * observations + weight) / (observations + 1.0);
                observations += 1.0;
            }
        }
    }
    let small_opacity = (p.flags & 8u) != 0u && sigmoid(opacity) <= p.min_opacity;
    let small_weight = (p.flags & 16u) != 0u && max_weight <= p.min_opacity;
    let stale = p.dead_after != 0u && (visits >> 16u) >= p.dead_after;
    let scale = max(max(bitcast<f32>(extra[model + 7u]), bitcast<f32>(extra[model + 8u])),
                    bitcast<f32>(extra[model + 9u]));
    let dead = small_opacity || small_weight || stale || scale <= -40.0;
    atomicStore(&status[at], bitcast<u32>(score));
    atomicStore(&status[at + 1u], bitcast<u32>(observations));
    atomicStore(&status[at + 2u], bitcast<u32>(oversize));
    atomicStore(&status[at + 3u], bitcast<u32>(max_weight));
    atomicStore(&status[at + 4u], bitcast<u32>(opacity));
    atomicStore(&status[at + 5u], u32(dead));
    if !finite(radius) || radius < 0.0 || !finite(opacity) || !finite(raster_score)
        || !finite(raster_max) || raster_max < 0.0 || raster_max > 1.0001
        || !finite(score) || !finite(oversize) || !finite(max_weight) {
        atomicOr(&status[p.capacity * STATE_WORDS], 1u);
    }
    if row == 0u && stride == 8u && raster[8u * p.rows + 7u] != 0u {
        atomicOr(&status[p.capacity * STATE_WORDS], 2u);
    }
    if (p.flags & 32u) != 0u && !survives_next_step(model, visits) {
        atomicOr(&status[p.capacity * STATE_WORDS], 4u);
    }
}

@compute @workgroup_size(64)
fn weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= p.rows { return; }
    let at = row * STATE_WORDS;
    let score = bitcast<f32>(source[at]);
    var weight = score;
    if p.mode == 2u {
        weight = (bitcast<f32>(source[at + 2u]) + 1e-3) * score_power(score, p.blend);
    }
    destination[3u * row] = bitcast<u32>(weight);
    destination[3u * row + 1u] = 0u;
    destination[3u * row + 2u] = u32(source[at + 5u] == 0u && score > 0.0);
}

@compute @workgroup_size(64)
fn count_dead(@builtin(global_invocation_id) gid: vec3<u32>) {
    let start = gid.x * DEAD_BLOCK;
    if start >= p.rows { return; }
    var count = 0u;
    for (var row = start; row < min(start + DEAD_BLOCK, p.rows); row++) {
        count += source[row * STATE_WORDS + 5u];
    }
    destination[gid.x] = count;
}

@compute @workgroup_size(64)
fn prefix_dead(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let blocks = (p.rows + DEAD_BLOCK - 1u) / DEAD_BLOCK;
    var count = 0u;
    for (var block = 0u; block < blocks; block++) {
        destination[block] = count;
        count += source[block];
    }
    destination[blocks] = count;
}

@compute @workgroup_size(64)
fn draw_status(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= p.rows { return; }
    let flags = source[row * 4u + 3u];
    if (flags & 2u) != 0u { atomicOr(&status[0], 1u); }
    if p.mode == 0u && (flags & 1u) != 0u { atomicAdd(&status[1], 1u); }
}

fn write_pair(pair: u32, donor: u32, slot: u32, opacity: f32) {
    let denominator = select(-opacity, log(1.0 + exp(-opacity) - p.factor), opacity >= -80.0);
    destination[3u * pair] = donor;
    destination[3u * pair + 1u] = slot;
    destination[3u * pair + 2u] = bitcast<u32>(log(p.factor) - denominator);
}

@compute @workgroup_size(64)
fn pair_relocate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let start = gid.x * DEAD_BLOCK;
    if start >= p.rows { return; }
    var pair = before[gid.x];
    for (var row = start; row < min(start + DEAD_BLOCK, p.rows) && pair < p.amount; row++) {
        if extra[row * STATE_WORDS + 5u] != 0u {
            let donor = source[4u * pair + 1u];
            write_pair(pair, donor, row, bitcast<f32>(extra[donor * STATE_WORDS + 4u]));
            pair++;
        }
    }
}

@compute @workgroup_size(64)
fn pair_growth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    if pair >= p.amount { return; }
    let donor = source[4u * pair + 1u];
    write_pair(pair, donor, p.rows + pair, bitcast<f32>(extra[donor * STATE_WORDS + 4u]));
}

@compute @workgroup_size(64)
fn migrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    if pair >= p.amount { return; }
    let donor = source[3u * pair] * STATE_WORDS;
    let slot = source[3u * pair + 1u] * STATE_WORDS;
    let next_opacity = source[3u * pair + 2u];
    let old_alpha = sigmoid(bitcast<f32>(destination[donor + 4u]));
    let max_weight = bitcast<f32>(destination[donor + 3u]) * sigmoid(bitcast<f32>(next_opacity)) / max(old_alpha, 1e-12);
    destination[slot] = destination[donor];
    destination[slot + 1u] = destination[donor + 1u];
    destination[slot + 3u] = bitcast<u32>(max_weight);
    destination[donor + 3u] = bitcast<u32>(max_weight);
    destination[slot + 4u] = next_opacity;
    destination[donor + 4u] = next_opacity;
}

@compute @workgroup_size(64)
fn reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= p.rows { return; }
    let at = row * STATE_WORDS;
    destination[at] = 0u;
    destination[at + 1u] = 0u;
    destination[at + 2u] = 0u;
    destination[at + 5u] = 0u;
    if row == 0u {
        destination[p.capacity * STATE_WORDS] |= source[0];
    }
}
