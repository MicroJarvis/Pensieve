var<workgroup> endpoints: array<vec4<f32>, 64>;

const BLOCK: u32 = 256u;
const LANES: u32 = 64u;
const FAMILIES: u32 = 7u;
const NON_SH: u32 = 14u;
const ADAM_EPS: f32 = 1e-15;
const INV_ADAM_EPS: f32 = 1.0 / ADAM_EPS;
const VALUE_RANGE_EPS: f32 = 1e-30;
const ATTR_OFFSETS: array<u32, 6> = array<u32, 6>(0u, 3u, 7u, 10u, 11u, NON_SH);
fn blocks() -> u32 {
    return (codec_capacity() + BLOCK - 1u) / BLOCK;
}

fn sh_words_per_row() -> u32 {
    return (codec_cells() + 1u) / 2u;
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
    return 2u * sh_words() + first * codec_capacity() + row * width + cell;
}

fn bounds_word(block: u32, family: u32) -> u32 {
    let base = 2u * sh_words() + NON_SH * codec_capacity();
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
        return vec2(bitcast<f32>(codec_read(row, 0u, field)), 0.0);
    }
    let first = bitcast<f32>(codec_read(row, 2u, field));
    let root = sqrt(max(bitcast<f32>(codec_read(row, 3u, field)), 0.0));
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

fn pack_family(block: u32, family: u32, lane: u32) {
    let first_row = block * BLOCK;
    var first_field = NON_SH;
    var width = codec_cells();
    if family >= 2u {
        first_field = ATTR_OFFSETS[family - 2u];
        width = ATTR_OFFSETS[family - 1u] - first_field;
    }

    let infinity = bitcast<f32>(0x7f800000u);
    var bounds = vec4(infinity, -infinity, infinity, -infinity);
    for (var row = first_row + lane; row < min(first_row + BLOCK, codec_count()); row += LANES) {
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
    bounds = select(endpoints[0], vec4(0.0), first_row >= codec_count());
    if lane == 0u {
        let at = bounds_word(block, family);
        codec_write(at, bitcast<u32>(bounds.x));
        codec_write(at + 1u, bitcast<u32>(bounds.y));
        if family != 0u {
            codec_write(at + 2u, bitcast<u32>(bounds.z));
            codec_write(at + 3u, bitcast<u32>(bounds.w));
        }
    }

    for (var row = first_row + lane; row < first_row + BLOCK; row += LANES) {
        if family <= 1u {
            for (var cell = 0u; cell < width; cell += 2u) {
                var word = 0u;
                if row < codec_count() {
                    word = encode_cell(row, first_field + cell, family, bounds);
                    if cell + 1u < width {
                        word |= encode_cell(row, first_field + cell + 1u, family, bounds) << 16u;
                    }
                }
                codec_write(sh_word(row, cell, family), word);
            }
        } else if row < codec_capacity() {
            for (var cell = 0u; cell < width; cell++) {
                var word = 0u;
                if row < codec_count() {
                    word = encode_cell(row, first_field + cell, family, bounds);
                }
                codec_write(adam_word(row, cell, family), word);
            }
        }
    }
}
