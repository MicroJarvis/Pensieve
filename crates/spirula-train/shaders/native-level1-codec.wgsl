// spirula-shader: native-level1-codec version: 1
struct Params {
    count: u32,
    capacity: u32,
    sh_cells: u32,
    noise_amplitude: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read_write> validation: atomic<u32>;
var<workgroup> endpoints: array<vec4<f32>, 64>;

const BLOCK: u32 = 256u;
const LANES: u32 = 64u;
const FAMILIES: u32 = 7u;
const NON_SH: u32 = 14u;
const ADAM_EPS: f32 = 1e-15;
const INV_ADAM_EPS: f32 = 1.0 / ADAM_EPS;
const VALUE_RANGE_EPS: f32 = 1e-30;
const ATTR_OFFSETS: array<u32, 6> = array<u32, 6>(0u, 3u, 7u, 10u, 11u, NON_SH);
const NO_SIZE_LIMIT: u32 = 0x7f800000u;
override SCREEN_LIMIT_BITS: u32 = NO_SIZE_LIMIT;
override SCREEN_HARDNESS_BITS: u32 = 0x3f800000u;
override WORLD_LOG_LIMIT_BITS: u32 = NO_SIZE_LIMIT;

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn row_word(row: u32, plane: u32, field: u32) -> u32 {
    if field < 11u {
        return 48u * row + 11u * plane + field;
    }
    let color_width = params.sh_cells + 3u;
    return 48u * params.count + color_width * (plane * params.count + row) + field - 11u;
}

fn candidate_radius_word(row: u32) -> u32 {
    return 48u * row + 44u;
}

fn clip_candidate_scales(row: u32) {
    var shrink = 0.0;
    if SCREEN_LIMIT_BITS != NO_SIZE_LIMIT {
        let radius = bitcast<f32>(output[candidate_radius_word(row)]);
        let factor = min(radius / bitcast<f32>(SCREEN_LIMIT_BITS), bitcast<f32>(SCREEN_HARDNESS_BITS));
        if factor > 1.0 {
            shrink = log(factor);
        }
    }
    if shrink == 0.0 && WORLD_LOG_LIMIT_BITS == NO_SIZE_LIMIT {
        return;
    }
    for (var field = 7u; field < 10u; field++) {
        let word = row_word(row, 0u, field);
        let scale = bitcast<f32>(output[word]) - shrink;
        var clipped = scale;
        if WORLD_LOG_LIMIT_BITS != NO_SIZE_LIMIT {
            clipped = min(scale, bitcast<f32>(WORLD_LOG_LIMIT_BITS));
        }
        output[word] = bitcast<u32>(clipped);
    }
}

fn candidate_value(row: u32, field: u32) -> f32 {
    return bitcast<f32>(output[row_word(row, 0u, field)]);
}

fn rotate_noise(quat: vec4<f32>, value: vec3<f32>) -> vec3<f32> {
    let doubled_cross = 2.0 * cross(quat.yzw, value);
    return value + quat.x * doubled_cross + cross(quat.yzw, doubled_cross);
}

fn add_candidate_noise(row: u32) {
    if params.noise_amplitude <= 0.0 || bitcast<f32>(output[candidate_radius_word(row)]) <= 0.0 {
        return;
    }
    let opacity = 1.0 / (1.0 + exp(-candidate_value(row, 10u)));
    let extent = sqrt(2.0 * log(max(255.0 * opacity, 1.0)));
    let strength = min(0.05 * params.noise_amplitude * extent * pow(1.0 - opacity, 150.0), 1.0);
    if strength == 0.0 {
        return;
    }
    let mean = vec3(candidate_value(row, 0u), candidate_value(row, 1u), candidate_value(row, 2u));
    let scale = vec3(candidate_value(row, 7u), candidate_value(row, 8u), candidate_value(row, 9u));
    let quat = vec4(candidate_value(row, 3u), candidate_value(row, 4u),
                    candidate_value(row, 5u), candidate_value(row, 6u));
    var seed = fract(vec4(dot(mean, mean), dot(mean, scale), dot(scale, scale), dot(quat, vec4(opacity)))
        * vec4(0.1031, 0.1030, 0.0973, 0.1099));
    seed += dot(seed, seed.wzxy + vec4(33.33));
    let sample = fract((seed.xxyz + seed.yzzw) * seed.zywx);
    let radial = sqrt(-2.0 * log(vec2(1.0) - sample.xy));
    let angle = 6.28318530718 * sample.zw;
    let normal = vec3(radial.x * cos(angle.x), radial.x * sin(angle.x), radial.y * cos(angle.y));
    let rotation = normalize(quat);
    let local = rotate_noise(vec4(rotation.x, -rotation.yzw), strength * normal);
    let moved = mean + rotate_noise(rotation, exp(scale) * local);
    for (var axis = 0u; axis < 3u; axis++) {
        output[row_word(row, 0u, axis)] = bitcast<u32>(moved[axis]);
    }
}

fn blocks() -> u32 {
    return (params.capacity + BLOCK - 1u) / BLOCK;
}

fn sh_words_per_row() -> u32 {
    return (params.sh_cells + 1u) / 2u;
}

fn sh_words() -> u32 {
    return blocks() * BLOCK * sh_words_per_row();
}

fn sh_word(row: u32, cell: u32, family: u32) -> u32 {
    return family * sh_words()
        + (row / BLOCK * sh_words_per_row() + cell / 2u) * BLOCK + row % BLOCK;
}

fn adam_word(row: u32, cell: u32, family: u32) -> u32 {
    let first = ATTR_OFFSETS[family - 2u];
    let width = ATTR_OFFSETS[family - 1u] - first;
    return 2u * sh_words() + first * params.capacity + row * width + cell;
}

fn bounds_word(block: u32, family: u32) -> u32 {
    let base = 2u * sh_words() + NON_SH * params.capacity;
    if family == 0u {
        return base + 2u * block;
    }
    return base + 2u * blocks() + 4u * ((family - 1u) * blocks() + block);
}

fn refined_division(numerator: f32, denominator: f32) -> f32 {
    let quotient = numerator / denominator;
    if !finite(quotient) || !finite(denominator) {
        return quotient;
    }
    let residual = fma(-quotient, denominator, numerator);
    return quotient + residual / denominator;
}

fn log_one_plus(value: f32) -> f32 {
    let sum = 1.0 + value;
    if sum == 1.0 {
        return value;
    }
    return log(sum) * refined_division(value, sum - 1.0);
}

fn exp_minus_one(value: f32) -> f32 {
    if abs(value) < 0.125 {
        return value * (1.0 + value * (0.5 + value * (1.0 / 6.0 + value * (1.0 / 24.0
            + value * (1.0 / 120.0 + value * (1.0 / 720.0))))));
    }
    return exp(value) - 1.0;
}

fn load_codec_cell(row: u32, field: u32, family: u32) -> vec2<f32> {
    if family == 0u {
        return vec2(bitcast<f32>(input[row_word(row, 0u, field)]), 0.0);
    }
    let first = bitcast<f32>(input[row_word(row, 2u, field)]);
    let root = sqrt(max(bitcast<f32>(input[row_word(row, 3u, field)]), 0.0));
    return vec2(refined_division(first, root + ADAM_EPS), log_one_plus(root * INV_ADAM_EPS));
}

fn codec_bounds_pair(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
    return vec4(min(left.x, right.x), max(left.y, right.y), min(left.z, right.z), max(left.w, right.w));
}

fn quantize(value: f32, bounds: vec2<f32>, epsilon: f32, largest_code: f32) -> u32 {
    let code = refined_division(largest_code * (value - bounds.x), max(bounds.y - bounds.x, epsilon));
    if !finite(code) {
        return 0u;
    }
    return u32(clamp(floor(code + 0.5), 0.0, largest_code));
}

fn encode_cell(row: u32, field: u32, family: u32, bounds: vec4<f32>) -> u32 {
    let values = load_codec_cell(row, field, family);
    if family == 0u {
        return quantize(values.x, bounds.xy, VALUE_RANGE_EPS, 65535.0);
    }
    if family == 1u {
        return quantize(values.x, bounds.xy, ADAM_EPS, 255.0)
            | (quantize(values.y, bounds.zw, ADAM_EPS, 255.0) << 8u);
    }
    return quantize(values.x, bounds.xy, ADAM_EPS, 65535.0)
        | (quantize(values.y, bounds.zw, ADAM_EPS, 65535.0) << 16u);
}

@compute @workgroup_size(64)
fn pack(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let block = group.x / FAMILIES;
    let family = group.x % FAMILIES;
    let first_row = block * BLOCK;
    var first_field = NON_SH;
    var width = params.sh_cells;
    if family >= 2u {
        first_field = ATTR_OFFSETS[family - 2u];
        width = ATTR_OFFSETS[family - 1u] - first_field;
    }

    let infinity = bitcast<f32>(0x7f800000u);
    var bounds = vec4(infinity, -infinity, infinity, -infinity);
    for (var row = first_row + lane; row < min(first_row + BLOCK, params.count); row += LANES) {
        for (var field = first_field; field < first_field + width; field++) {
            let values = load_codec_cell(row, field, family);
            bounds = codec_bounds_pair(bounds, vec4(values.x, values.x, values.y, values.y));
        }
    }
    endpoints[lane] = bounds;
    workgroupBarrier();
    for (var offset = LANES / 2u; offset > 0u; offset /= 2u) {
        if lane < offset {
            endpoints[lane] = codec_bounds_pair(endpoints[lane], endpoints[lane + offset]);
        }
        workgroupBarrier();
    }
    bounds = select(endpoints[0], vec4(0.0), first_row >= params.count);
    if lane == 0u {
        let at = bounds_word(block, family);
        output[at] = bitcast<u32>(bounds.x);
        output[at + 1u] = bitcast<u32>(bounds.y);
        if family != 0u {
            output[at + 2u] = bitcast<u32>(bounds.z);
            output[at + 3u] = bitcast<u32>(bounds.w);
        }
    }

    for (var row = first_row + lane; row < first_row + BLOCK; row += LANES) {
        if family <= 1u {
            for (var cell = 0u; cell < width; cell += 2u) {
                var word = 0u;
                if row < params.count {
                    word = encode_cell(row, first_field + cell, family, bounds);
                    if cell + 1u < width {
                        word |= encode_cell(row, first_field + cell + 1u, family, bounds) << 16u;
                    }
                }
                output[sh_word(row, cell, family)] = word;
            }
        } else if row < params.capacity {
            for (var cell = 0u; cell < width; cell++) {
                var word = 0u;
                if row < params.count {
                    word = encode_cell(row, first_field + cell, family, bounds);
                }
                output[adam_word(row, cell, family)] = word;
            }
        }
    }
}

fn decode_cell(code: u32, raw_bounds: vec2<f32>, inv_largest_code: f32) -> f32 {
    let bounds = select(vec2(0.0), raw_bounds, finite(raw_bounds.x) && finite(raw_bounds.y));
    return bounds.x + (bounds.y - bounds.x) * (f32(code) * inv_largest_code);
}

fn load_bounds(block: u32, family: u32) -> vec4<f32> {
    let at = bounds_word(block, family);
    var bounds = vec4(bitcast<f32>(input[at]), bitcast<f32>(input[at + 1u]), 0.0, 0.0);
    if family != 0u {
        bounds.z = bitcast<f32>(input[at + 2u]);
        bounds.w = bitcast<f32>(input[at + 3u]);
    }
    return bounds;
}

fn unpack_adam(row: u32, field: u32, codes: vec2<u32>, bounds: vec4<f32>, inv_code: f32) {
    let normalized_first = decode_cell(codes.x, bounds.xy, inv_code);
    let log_root = decode_cell(codes.y, bounds.zw, inv_code);
    let root = ADAM_EPS * exp_minus_one(log_root);
    output[row_word(row, 2u, field)] = bitcast<u32>(normalized_first * (root + ADAM_EPS));
    output[row_word(row, 3u, field)] = bitcast<u32>(root * root);
}

@compute @workgroup_size(64)
fn unpack(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let row = invocation.x;
    if row >= params.count {
        return;
    }
    let block = row / BLOCK;
    let sh_bounds = load_bounds(block, 0u);
    let sh_adam_bounds = load_bounds(block, 1u);
    for (var cell = 0u; cell < params.sh_cells; cell++) {
        let shift = (cell % 2u) * 16u;
        let value = (input[sh_word(row, cell, 0u)] >> shift) & 65535u;
        let moment = input[sh_word(row, cell, 1u)] >> shift;
        let field = NON_SH + cell;
        output[row_word(row, 0u, field)] = bitcast<u32>(decode_cell(value, sh_bounds.xy, 1.0 / 65535.0));
        unpack_adam(row, field, vec2(moment & 255u, (moment >> 8u) & 255u), sh_adam_bounds, 1.0 / 255.0);
    }
    for (var family = 2u; family < FAMILIES; family++) {
        let first_field = ATTR_OFFSETS[family - 2u];
        let width = ATTR_OFFSETS[family - 1u] - first_field;
        let bounds = load_bounds(block, family);
        for (var cell = 0u; cell < width; cell++) {
            let moment = input[adam_word(row, cell, family)];
            unpack_adam(row, first_field + cell, vec2(moment & 65535u, moment >> 16u), bounds, 1.0 / 65535.0);
        }
    }
    clip_candidate_scales(row);
    add_candidate_noise(row);
}

@compute @workgroup_size(64)
fn validate(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let row = invocation.x;
    if row >= params.count {
        return;
    }
    var valid = true;
    if params.noise_amplitude > 0.0 {
        for (var axis = 0u; axis < 3u; axis++) {
            valid = valid && finite(bitcast<f32>(input[row_word(row, 0u, axis)]));
        }
    }
    if SCREEN_LIMIT_BITS != NO_SIZE_LIMIT {
        let radius = bitcast<f32>(input[candidate_radius_word(row)]);
        valid = valid && finite(radius) && radius >= 0.0 && radius <= 1.0;
    }
    if SCREEN_LIMIT_BITS != NO_SIZE_LIMIT || WORLD_LOG_LIMIT_BITS != NO_SIZE_LIMIT {
        for (var field = 7u; field < 10u; field++) {
            valid = valid && finite(bitcast<f32>(input[row_word(row, 0u, field)]));
        }
    }
    for (var field = 0u; field < NON_SH + params.sh_cells; field++) {
        let first = bitcast<f32>(input[row_word(row, 2u, field)]);
        let second = bitcast<f32>(input[row_word(row, 3u, field)]);
        valid = valid && finite(first) && finite(second) && second >= 0.0
            && finite(first / (sqrt(second) + ADAM_EPS));
        if field >= NON_SH {
            valid = valid && finite(bitcast<f32>(input[row_word(row, 0u, field)]));
        }
    }
    if !valid {
        atomicMax(&validation, row + 1u);
    }
}

@compute @workgroup_size(64)
fn validate_refined(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let row = invocation.x;
    if row >= params.count { return; }
    let radius = bitcast<f32>(input[candidate_radius_word(row)]);
    let quat = vec4(bitcast<f32>(input[row_word(row, 0u, 3u)]),
                    bitcast<f32>(input[row_word(row, 0u, 4u)]),
                    bitcast<f32>(input[row_word(row, 0u, 5u)]),
                    bitcast<f32>(input[row_word(row, 0u, 6u)]));
    let norm = dot(quat, quat);
    var valid = finite(radius) && radius >= 0.0 && radius <= 1.0 && finite(norm) && norm > 0.0;
    for (var field = 0u; field < NON_SH; field++) {
        valid = valid && finite(bitcast<f32>(input[row_word(row, 0u, field)]));
    }
    if !valid { atomicMax(&validation, row + 1u); }
}
