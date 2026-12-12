// spirula-shader: native-appearance-forward version: 1
struct Params {
    image: vec4<u32>,
    grid: vec4<u32>,
    offsets: vec4<u32>,
    background: vec4<f32>,
    matrix_x: vec4<f32>,
    matrix_y: vec4<f32>,
    matrix_z: vec4<f32>,
}

struct ResultBuffer {
    status: array<atomic<u32>, 4>,
    words: array<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: ResultBuffer;
@group(0) @binding(3) var<storage, read> table: array<f32>;

const RAW16 = 1u;
const PPISP = 2u;
const GRID = 4u;
const BLEND = 8u;
const ENCODE = 16u;
const LINEAR = 32u;
const PPISP_AFTER_ENCODE = 64u;
const ROUND_PRE_GRID = 128u;
const PIXEL_BACKGROUND = 256u;
const NO_ERROR = 0xffffffffu;

fn enabled(flag: u32) -> bool {
    return (params.image.w & flag) != 0u;
}

fn classify(word: u32, half_range: bool) -> u32 {
    let magnitude = word & 0x7fffffffu;
    if magnitude > 0x7f800000u { return 1u; }
    if magnitude == 0x7f800000u { return 2u; }
    if half_range && magnitude > 0x477fe000u { return 3u; }
    return 0u;
}

fn half_bits(word: u32) -> u32 {
    let sign = (word >> 16u) & 0x8000u;
    let magnitude = word & 0x7fffffffu;
    if magnitude < 0x33000000u { return sign; }
    if magnitude < 0x38800000u {
        let significand = (magnitude & 0x7fffffu) | 0x800000u;
        let shift = 126u - (magnitude >> 23u);
        let quotient = significand >> shift;
        let bias = (1u << (shift - 1u)) - 1u;
        return sign | ((significand + bias + (quotient & 1u)) >> shift);
    }
    let biased = magnitude - 0x38000000u;
    return sign | ((biased + 0xfffu + ((biased >> 13u) & 1u)) >> 13u);
}

fn from_half(word: u32) -> f32 {
    return unpack2x16float(word & 0xffffu).x;
}

fn raw_words(pixel: u32) -> vec3<u32> {
    let base = pixel * params.offsets.w;
    return vec3<u32>(source[base], source[base + 1u], source[base + 2u]);
}

fn validated_raw(pixel: u32) -> vec3<u32> {
    let raw = raw_words(pixel);
    var stored = raw;
    for (var channel = 0u; channel < 3u; channel++) {
        let word = raw[channel];
        if classify(word, enabled(RAW16)) != 0u {
            atomicMin(&output.status[0], pixel * 3u + channel);
            stored[channel] = 0u;
        } else if enabled(RAW16) {
            stored[channel] = half_bits(word);
        }
    }
    return stored;
}

fn apply_ppisp(rgb: vec3<f32>, coefficients: array<f32, 9>) -> vec3<f32> {
    let blue = vec3<f32>(0.0480542*coefficients[1] - 0.0043631*coefficients[2], -0.0043631*coefficients[1] + 0.0481283*coefficients[2], 1.0);
    let red = vec3<f32>(1.0 + (0.0580570*coefficients[3] - 0.0179872*coefficients[4]), -0.0179872*coefficients[3] + 0.0431061*coefficients[4], 1.0);
    let green = vec3<f32>(0.0433336*coefficients[5] - 0.0180537*coefficients[6], 1.0 + (-0.0180537*coefficients[5] + 0.0580500*coefficients[6]), 1.0);
    let gray = vec3<f32>(1.0/3.0 + (0.0128369*coefficients[7] - 0.0034654*coefficients[8]),
                         1.0/3.0 + (-0.0034654*coefficients[7] + 0.0128158*coefficients[8]), 1.0);
    let nullspace = transpose(mat3x3<f32>(cross(gray, blue), cross(gray, red), cross(gray, green)));
    var weights = cross(nullspace[0], nullspace[1]);
    if dot(weights, weights) < 1.0e-20 {
        weights = cross(nullspace[0], nullspace[2]);
        if dot(weights, weights) < 1.0e-20 {
            weights = cross(nullspace[1], nullspace[2]);
        }
    }
    let base = blue * weights.x;
    var homography = mat3x3<f32>(red * weights.y - base, green * weights.z - base, base);
    if abs(base.z) > 1.0e-20 { homography *= 1.0 / base.z; }
    let exposed = rgb * exp2(coefficients[0]);
    let intensity = exposed.x + exposed.y + exposed.z;
    let rgi = homography * vec3<f32>(exposed.xy, intensity);
    let adjusted = rgi.xy * (intensity / max(rgi.z, 0.0001 * abs(intensity) + 1.0e-8));
    return vec3<f32>(adjusted, intensity - adjusted.x - adjusted.y);
}

fn srgb_decode(value: vec3<f32>) -> vec3<f32> {
    return select(pow(max((value + 0.055) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4)),
        value / 12.92, value < vec3<f32>(0.04045));
}

fn srgb_encode(value: vec3<f32>) -> vec3<f32> {
    let positive = max(value, vec3<f32>(0.0));
    return select(1.055 * pow(positive, vec3<f32>(1.0 / 2.4)) - 0.055,
        12.92 * positive, positive < vec3<f32>(0.0031308));
}

fn encode(value: vec3<f32>) -> vec3<f32> {
    let linear = select(srgb_decode(value), value, enabled(LINEAR));
    return srgb_encode(vec3<f32>(dot(params.matrix_x.xyz, linear),
        dot(params.matrix_y.xyz, linear), dot(params.matrix_z.xyz, linear)));
}

fn pre_grid(raw: vec3<f32>, transmittance: f32, pixel: u32) -> vec3<f32> {
    var rgb = raw;
    if enabled(BLEND) {
        var background = params.background.xyz;
        if enabled(PIXEL_BACKGROUND) {
            let offset = pixel * params.offsets.w + 4u;
            background = bitcast<vec3<f32>>(vec3<u32>(source[offset], source[offset + 1u], source[offset + 2u]));
        }
        rgb += transmittance * background;
    }
    var coefficients: array<f32, 9>;
    if enabled(PPISP) {
        for (var channel = 0u; channel < 9u; channel++) {
            coefficients[channel] = table[params.grid.w + channel];
        }
        if !enabled(PPISP_AFTER_ENCODE) { rgb = apply_ppisp(rgb, coefficients); }
    }
    if enabled(ENCODE) { rgb = encode(rgb); }
    if enabled(PPISP) && enabled(PPISP_AFTER_ENCODE) { rgb = apply_ppisp(rgb, coefficients); }
    for (var channel = 0u; channel < 3u; channel++) {
        let word = bitcast<u32>(rgb[channel]);
        if classify(word, enabled(ROUND_PRE_GRID)) != 0u {
            atomicMin(&output.status[1], 3u * pixel + channel);
            rgb[channel] = 0.0;
        } else if enabled(ROUND_PRE_GRID) {
            rgb[channel] = from_half(half_bits(word));
        }
    }
    return rgb;
}

fn lerp_scalar(first: f32, second: f32, fraction: f32) -> f32 {
    return first * (1.0 - fraction) + second * fraction;
}

fn grid_offset(position: vec3<u32>) -> u32 {
    return params.offsets.z + ((position.z * params.grid.y + position.y)
        * params.grid.x + position.x) * 9u;
}

fn apply_grid(pixel: u32, rgb: vec3<f32>) -> vec3<f32> {
    let extent = params.image.xy;
    let position = vec2<u32>(pixel % extent.x, pixel / extent.x);
    let gray = clamp(dot(rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
    let point = vec3<f32>(vec2<f32>(position) / vec2<f32>(max(extent - 1u, vec2<u32>(1u))), gray)
        * vec3<f32>(params.grid.xyz - 1u);
    let low = vec3<u32>(point);
    let high = min(low + 1u, params.grid.xyz - 1u);
    let fraction = point - vec3<f32>(low);
    let corner000 = grid_offset(low);
    let corner100 = grid_offset(vec3<u32>(high.x, low.yz));
    let corner010 = grid_offset(vec3<u32>(low.x, high.y, low.z));
    let corner110 = grid_offset(vec3<u32>(high.xy, low.z));
    let corner001 = grid_offset(vec3<u32>(low.xy, high.z));
    let corner101 = grid_offset(vec3<u32>(high.x, low.y, high.z));
    let corner011 = grid_offset(vec3<u32>(low.x, high.yz));
    let corner111 = grid_offset(high);
    var sampled: array<f32, 9>;
    for (var channel = 0u; channel < 9u; channel++) {
        let near = lerp_scalar(lerp_scalar(table[corner000 + channel], table[corner100 + channel], fraction.x),
            lerp_scalar(table[corner010 + channel], table[corner110 + channel], fraction.x), fraction.y);
        let far = lerp_scalar(lerp_scalar(table[corner001 + channel], table[corner101 + channel], fraction.x),
            lerp_scalar(table[corner011 + channel], table[corner111 + channel], fraction.x), fraction.y);
        sampled[channel] = lerp_scalar(near, far, fraction.z);
    }
    return apply_ppisp(rgb, sampled);
}

fn store_rgb(offset: u32, value: vec3<f32>) {
    for (var channel = 0u; channel < 3u; channel++) {
        output.words[offset + channel - 4u] = bitcast<u32>(value[channel]);
    }
}

fn finish_pixel(pixel: u32, raw: vec3<f32>) {
    var transmittance = 0.0;
    if enabled(BLEND) { transmittance = bitcast<f32>(source[pixel * params.offsets.w + 3u]); }
    let pre = pre_grid(raw, transmittance, pixel);
    if params.offsets.y != 0u { store_rgb(params.offsets.y + 3u * pixel, pre); }
    var corrected = pre;
    if enabled(GRID) { corrected = apply_grid(pixel, pre); }
    for (var channel = 0u; channel < 3u; channel++) {
        let word = bitcast<u32>(corrected[channel]);
        if classify(word, enabled(ROUND_PRE_GRID)) != 0u {
            atomicMin(&output.status[1], 3u * pixel + channel);
        } else if enabled(ROUND_PRE_GRID) {
            corrected[channel] = from_half(half_bits(word));
        }
    }
    store_rgb(params.offsets.x + 3u * pixel, corrected);
}

@compute @workgroup_size(64)
fn forward(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.x * 2u;
    if pixel >= params.image.z { return; }
    let first = validated_raw(pixel);
    let has_second = pixel + 1u < params.image.z;
    var second = vec3<u32>(0u);
    if has_second { second = validated_raw(pixel + 1u); }
    if enabled(RAW16) {
        let base = 3u * id.x;
        output.words[base] = first.x | (first.y << 16u);
        output.words[base + 1u] = first.z | (second.x << 16u);
        output.words[base + 2u] = second.y | (second.z << 16u);
        finish_pixel(pixel, vec3<f32>(from_half(first.x), from_half(first.y), from_half(first.z)));
        if has_second {
            finish_pixel(pixel + 1u, vec3<f32>(from_half(second.x), from_half(second.y), from_half(second.z)));
        }
    } else {
        finish_pixel(pixel, bitcast<vec3<f32>>(first));
        if has_second { finish_pixel(pixel + 1u, bitcast<vec3<f32>>(second)); }
    }
}

@compute @workgroup_size(64)
fn diagnose(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x == 0u {
        let first = atomicLoad(&output.status[0]);
        if first != NO_ERROR {
            let word = raw_words(first / 3u)[first % 3u];
            atomicStore(&output.status[2], classify(word, enabled(RAW16)));
            atomicStore(&output.status[3], word);
        }
        _ = table[0];
    }
}

@compute @workgroup_size(64)
fn replay(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.x;
    if pixel >= params.image.z { return; }
    let base = (pixel / 2u) * 3u;
    let offset = (pixel & 1u) * 3u;
    var raw: vec3<f32>;
    for (var channel = 0u; channel < 3u; channel++) {
        let lane = offset + channel;
        raw[channel] = from_half(output.words[base + lane / 2u] >> ((lane & 1u) * 16u));
    }
    var transmittance = 0.0;
    if enabled(BLEND) { transmittance = bitcast<f32>(source[pixel * params.offsets.w + 3u]); }
    store_rgb(params.offsets.x + 3u * pixel, pre_grid(raw, transmittance, pixel));
}
