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
@group(0) @binding(4) var<storage, read_write> grid_gradients: array<atomic<u32>>;

const RAW16 = 1u;
const PPISP = 2u;
const GRID = 4u;
const BLEND = 8u;
const ENCODE = 16u;
const LINEAR = 32u;
const PPISP_AFTER_ENCODE = 64u;
const ROUND_PRE_GRID = 128u;
const PIXEL_BACKGROUND = 256u;
const DEVICE_RASTER = 512u;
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
    if enabled(DEVICE_RASTER) {
        let base = pixel * 8u;
        let coverage = bitcast<f32>(source[base + 3u]);
        let expected = source[base + 4u];
        let median = source[base + 5u];
        if source[base + 6u] != 0u || !(coverage >= 0.0 && coverage <= 1.0)
            || classify(expected, false) != 0u || bitcast<f32>(expected) < 0.0
            || classify(median, false) != 0u || bitcast<f32>(median) < 0.0 {
            atomicMin(&output.status[1], pixel * 3u);
        }
    }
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

const PPISP_BLUE = mat2x2<f32>(0.0480542, -0.0043631, -0.0043631, 0.0481283);
const PPISP_RED = mat2x2<f32>(0.0580570, -0.0179872, -0.0179872, 0.0431061);
const PPISP_GREEN = mat2x2<f32>(0.0433336, -0.0180537, -0.0180537, 0.0580500);
const PPISP_GRAY = mat2x2<f32>(0.0128369, -0.0034654, -0.0034654, 0.0128158);

struct HomographyState {
    targets: mat3x3<f32>,
    gray: vec3<f32>,
    nullspace: mat3x3<f32>,
    cross_rows: vec2<u32>,
    weights: vec3<f32>,
    unnormalized: mat3x3<f32>,
}

fn ppisp_homography_state(coefficients: array<f32, 9>) -> HomographyState {
    let blue = vec3<f32>(PPISP_BLUE * vec2<f32>(coefficients[1], coefficients[2]), 1.0);
    let red = vec3<f32>(vec2<f32>(1.0, 0.0) + PPISP_RED * vec2<f32>(coefficients[3], coefficients[4]), 1.0);
    let green = vec3<f32>(vec2<f32>(0.0, 1.0) + PPISP_GREEN * vec2<f32>(coefficients[5], coefficients[6]), 1.0);
    let gray = vec3<f32>(vec2<f32>(1.0/3.0) + PPISP_GRAY * vec2<f32>(coefficients[7], coefficients[8]), 1.0);
    let nullspace = transpose(mat3x3<f32>(cross(gray, blue), cross(gray, red), cross(gray, green)));
    var rows = vec2<u32>(0u, 1u);
    var weights = cross(nullspace[rows.x], nullspace[rows.y]);
    if dot(weights, weights) < 1.0e-20 {
        rows.y = 2u;
        weights = cross(nullspace[0], nullspace[2]);
        if dot(weights, weights) < 1.0e-20 {
            rows.x = 1u;
            weights = cross(nullspace[1], nullspace[2]);
        }
    }
    let base = blue * weights.x;
    return HomographyState(mat3x3<f32>(blue, red, green), gray, nullspace, rows, weights,
        mat3x3<f32>(red * weights.y - base, green * weights.z - base, base));
}

fn ppisp_homography(coefficients: array<f32, 9>) -> mat3x3<f32> {
    var homography = ppisp_homography_state(coefficients).unnormalized;
    if abs(homography[2].z) > 1.0e-20 { homography *= 1.0 / homography[2].z; }
    return homography;
}

fn ppisp_parameter_vjp(coefficients: array<f32, 9>, exposure_grad: f32,
    homography_grad: mat3x3<f32>) -> array<f32, 9> {
    let state = ppisp_homography_state(coefficients);
    let norm = state.unnormalized[2].z;
    var grad = homography_grad;
    if abs(norm) > 1.0e-20 {
        let inverse_norm = 1.0 / norm;
        grad *= inverse_norm;
        let norm_grad = dot(grad[0], state.unnormalized[0]) + dot(grad[1], state.unnormalized[1])
            + dot(grad[2], state.unnormalized[2]);
        grad[2].z -= norm_grad * inverse_norm;
    }
    let weighted_grad = mat3x3<f32>(grad[2] - grad[0] - grad[1], grad[0], grad[1]);
    let weight_grad = vec3<f32>(dot(weighted_grad[0], state.targets[0]),
        dot(weighted_grad[1], state.targets[1]), dot(weighted_grad[2], state.targets[2]));
    let rows = state.cross_rows;
    var row_grad = mat3x3<f32>();
    row_grad[rows.x] = cross(state.nullspace[rows.y], weight_grad);
    row_grad[rows.y] = cross(weight_grad, state.nullspace[rows.x]);
    let cross_grad = transpose(row_grad);
    let blue_grad = weighted_grad[0] * state.weights.x + cross(cross_grad[0], state.gray);
    let red_grad = weighted_grad[1] * state.weights.y + cross(cross_grad[1], state.gray);
    let green_grad = weighted_grad[2] * state.weights.z + cross(cross_grad[2], state.gray);
    let gray_grad = cross(state.targets[0], cross_grad[0])
        + cross(state.targets[1], cross_grad[1]) + cross(state.targets[2], cross_grad[2]);
    let blue = transpose(PPISP_BLUE) * blue_grad.xy;
    let red = transpose(PPISP_RED) * red_grad.xy;
    let green = transpose(PPISP_GREEN) * green_grad.xy;
    let gray = transpose(PPISP_GRAY) * gray_grad.xy;
    return array<f32, 9>(exposure_grad, blue.x, blue.y, red.x, red.y, green.x, green.y, gray.x, gray.y);
}

fn apply_ppisp(rgb: vec3<f32>, coefficients: array<f32, 9>) -> vec3<f32> {
    let homography = ppisp_homography(coefficients);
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

fn background_at(pixel: u32) -> vec3<f32> {
    if enabled(PIXEL_BACKGROUND) {
        let offset = pixel * params.offsets.w + 4u;
        return bitcast<vec3<f32>>(vec3<u32>(source[offset], source[offset + 1u], source[offset + 2u]));
    }
    return params.background.xyz;
}

fn transmittance_at(pixel: u32) -> f32 {
    if enabled(BLEND) { return bitcast<f32>(source[pixel * params.offsets.w + 3u]); }
    return 0.0;
}

fn ppisp_coefficients() -> array<f32, 9> {
    var coefficients: array<f32, 9>;
    for (var channel = 0u; channel < 9u; channel++) {
        coefficients[channel] = table[channel];
    }
    return coefficients;
}

fn pre_grid(raw: vec3<f32>, transmittance: f32, pixel: u32) -> vec3<f32> {
    var rgb = raw;
    if enabled(BLEND) { rgb += transmittance * background_at(pixel); }
    var coefficients: array<f32, 9>;
    if enabled(PPISP) { coefficients = ppisp_coefficients(); }
    if enabled(PPISP) && !enabled(PPISP_AFTER_ENCODE) { rgb = apply_ppisp(rgb, coefficients); }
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

struct GridSample {
    corners: array<u32, 8>,
    fraction: vec3<f32>,
    gray_raw: f32,
}

fn grid_sample(pixel: u32, rgb: vec3<f32>) -> GridSample {
    let extent = params.image.xy;
    let position = vec2<u32>(pixel % extent.x, pixel / extent.x);
    let gray_raw = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
    let gray = clamp(gray_raw, 0.0, 1.0);
    let point = vec3<f32>(vec2<f32>(position) / vec2<f32>(max(extent - 1u, vec2<u32>(1u))), gray)
        * vec3<f32>(params.grid.xyz - 1u);
    let low = vec3<u32>(point);
    let high = min(low + 1u, params.grid.xyz - 1u);
    let fraction = point - vec3<f32>(low);
    let corners = array<u32, 8>(
        grid_offset(low), grid_offset(vec3<u32>(high.x, low.yz)),
        grid_offset(vec3<u32>(low.x, high.y, low.z)), grid_offset(vec3<u32>(high.xy, low.z)),
        grid_offset(vec3<u32>(low.xy, high.z)), grid_offset(vec3<u32>(high.x, low.y, high.z)),
        grid_offset(vec3<u32>(low.x, high.yz)), grid_offset(high));
    return GridSample(corners, fraction, gray_raw);
}

fn grid_coefficients(sample: GridSample) -> array<f32, 9> {
    let corners = sample.corners;
    let fraction = sample.fraction;
    var sampled: array<f32, 9>;
    for (var channel = 0u; channel < 9u; channel++) {
        let near = lerp_scalar(lerp_scalar(table[corners[0] + channel], table[corners[1] + channel], fraction.x),
            lerp_scalar(table[corners[2] + channel], table[corners[3] + channel], fraction.x), fraction.y);
        let far = lerp_scalar(lerp_scalar(table[corners[4] + channel], table[corners[5] + channel], fraction.x),
            lerp_scalar(table[corners[6] + channel], table[corners[7] + channel], fraction.x), fraction.y);
        sampled[channel] = lerp_scalar(near, far, fraction.z);
    }
    return sampled;
}

fn apply_grid(pixel: u32, rgb: vec3<f32>) -> vec3<f32> {
    return apply_ppisp(rgb, grid_coefficients(grid_sample(pixel, rgb)));
}

fn store_rgb(offset: u32, value: vec3<f32>) {
    for (var channel = 0u; channel < 3u; channel++) {
        output.words[offset + channel - 4u] = bitcast<u32>(value[channel]);
    }
}

fn finish_pixel(pixel: u32, raw: vec3<f32>) {
    let pre = pre_grid(raw, transmittance_at(pixel), pixel);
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
fn forward(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let pair = linear_group(group, dimensions) * 64u + lane;
    let pixel = pair * 2u;
    if pixel >= params.image.z { return; }
    let first = validated_raw(pixel);
    let has_second = pixel + 1u < params.image.z;
    var second = vec3<u32>(0u);
    if has_second { second = validated_raw(pixel + 1u); }
    if enabled(RAW16) {
        let base = 3u * pair;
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

fn load_raw16(pixel: u32) -> vec3<f32> {
    let base = (pixel / 2u) * 3u;
    let offset = (pixel & 1u) * 3u;
    var raw: vec3<f32>;
    for (var channel = 0u; channel < 3u; channel++) {
        let lane = offset + channel;
        raw[channel] = from_half(output.words[base + lane / 2u] >> ((lane & 1u) * 16u));
    }
    return raw;
}

@compute @workgroup_size(64)
fn replay(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let pixel = linear_group(group, dimensions) * 64u + lane;
    if pixel >= params.image.z { return; }
    store_rgb(params.offsets.x + 3u * pixel, pre_grid(load_raw16(pixel), transmittance_at(pixel), pixel));
}

fn linear_group(group: vec3<u32>, dimensions: vec3<u32>) -> u32 {
    return group.y * dimensions.x + group.x;
}

struct PpispAdjoint {
    rgb: vec3<f32>,
    exposure: f32,
    homography: mat3x3<f32>,
}

fn ppisp_vjp(rgb: vec3<f32>, coefficients: array<f32, 9>, gradient: vec3<f32>) -> PpispAdjoint {
    let homography = ppisp_homography(coefficients);
    let scale = exp2(coefficients[0]);
    let exposed = rgb * scale;
    let intensity = exposed.x + exposed.y + exposed.z;
    let rgi_in = vec3<f32>(exposed.xy, intensity);
    let rgi_out = homography * rgi_in;
    let floor_z = 0.0001 * abs(intensity) + 1.0e-8;
    let z = max(rgi_out.z, floor_z);
    let norm = intensity / z;
    let grad_xy = gradient.xy - gradient.z;
    let grad_norm = dot(rgi_out.xy, grad_xy);
    let grad_z = -grad_norm * norm / z;
    let weight_z = select(select(0.5, 1.0, rgi_out.z > floor_z), 0.0, rgi_out.z < floor_z);
    let grad_rgi_out = vec3<f32>(norm * grad_xy, weight_z * grad_z);
    let grad_rgi_in = transpose(homography) * grad_rgi_out;
    let grad_intensity = gradient.z + grad_norm / z
        + (1.0 - weight_z) * grad_z * 0.0001 * sign(intensity) + grad_rgi_in.z;
    let grad_exposed = vec3<f32>(grad_rgi_in.xy, 0.0) + grad_intensity;
    let grad_homography = mat3x3<f32>(grad_rgi_out * rgi_in.x,
        grad_rgi_out * rgi_in.y, grad_rgi_out * rgi_in.z);
    return PpispAdjoint(grad_exposed * scale, dot(grad_exposed, exposed) * 0.69314718056, grad_homography);
}

fn encode_vjp(value: vec3<f32>, gradient: vec3<f32>) -> vec3<f32> {
    let linear = select(srgb_decode(value), value, enabled(LINEAR));
    let matrix = mat3x3<f32>(params.matrix_x.xyz, params.matrix_y.xyz, params.matrix_z.xyz);
    let converted = transpose(matrix) * linear;
    let encode_derivative = select((1.055 / 2.4) *
        pow(max(converted, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4 - 1.0)),
        vec3<f32>(12.92), converted < vec3<f32>(0.0031308));
    let grad_linear = matrix * select(gradient * encode_derivative, vec3<f32>(0.0), converted < vec3<f32>(0.0));
    let decode_derivative = select((2.4 / 1.055) *
        pow(max((value + 0.055) / 1.055, vec3<f32>(0.0)), vec3<f32>(1.4)),
        vec3<f32>(1.0 / 12.92), value < vec3<f32>(0.04045));
    return select(grad_linear * decode_derivative, grad_linear, enabled(LINEAR));
}

fn load_output_rgb(offset: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(output.words[offset - 4u],
        output.words[offset - 3u], output.words[offset - 2u]));
}

@compute @workgroup_size(64)
fn import_loss_adjoint(@builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) dimensions: vec3<u32>) {
    let pixel = linear_group(group, dimensions) * 64u + lane;
    if pixel >= params.image.z { return; }
    let base = 8u * pixel;
    for (var channel = 0u; channel < 3u; channel++) {
        let value = atomicLoad(&grid_gradients[base + channel]);
        if classify(value, false) != 0u {
            atomicMin(&output.status[1], pixel * 3u + channel);
        }
        output.words[params.offsets.x + pixel * 3u + channel - 4u] = value;
    }
}

@compute @workgroup_size(64)
fn export_raster_adjoint(@builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) dimensions: vec3<u32>) {
    let pixel = linear_group(group, dimensions) * 64u + lane;
    if pixel >= params.image.z { return; }
    let base = 8u * pixel;
    let packed_rgb = params.offsets.x + 3u * pixel - 4u;
    for (var channel = 0u; channel < 3u; channel++) {
        let value = output.words[packed_rgb + channel];
        if classify(value, false) != 0u {
            atomicMin(&output.status[1], pixel * 3u + channel);
        }
        atomicStore(&grid_gradients[base + channel], value);
    }
    let transmittance = bitcast<f32>(output.words[params.offsets.x + 3u * params.image.z + pixel - 4u]);
    let alpha = bitcast<f32>(atomicLoad(&grid_gradients[base + 3u])) - transmittance;
    if classify(bitcast<u32>(alpha), false) != 0u {
        atomicMin(&output.status[1], pixel * 3u);
    }
    atomicStore(&grid_gradients[base + 3u], bitcast<u32>(alpha));
}

fn finite_or_zero(value: f32) -> f32 {
    return select(value, 0.0, classify(bitcast<u32>(value), false) != 0u);
}

// The CPU rounds each intermediate to FP32. In particular, contracting the
// last matrix product with the image adjoint can turn exact cancellation into
// an entire first AdaGrad step. Observe the bits at each rounding boundary.
fn rounded(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    return select(x, bitcast<f32>(0x7fc00000u), (bits & 0x7fffffffu) > 0x7f800000u);
}

// Decompose a finite nonzero magnitude without feeding a subnormal to
// floating point hardware. The significand is in [1, 2).
struct Magnitude {
    significand: f32,
    exponent: i32,
}

fn magnitude(bits: u32) -> Magnitude {
    let shift = select(0u, countLeadingZeros(bits) - 8u, bits < 0x800000u);
    let mantissa = ((bits << shift) & 0x7fffffu) | 0x3f800000u;
    return Magnitude(bitcast<f32>(mantissa), i32(max(bits >> 23u, 1u)) - 127 - i32(shift));
}

// All optimizer divisors are positive. Normalize both operands first so
// even a divisor near f32::MAX has a representable reciprocal on Metal.
fn quotient(x: f32, y: f32) -> f32 {
    let sign = bitcast<u32>(x) & 0x80000000u;
    let bits = bitcast<u32>(x) & 0x7fffffffu;
    if bits == 0u || bits >= 0x7f800000u { return x; }
    if bitcast<u32>(y) >= 0x7f800000u { return bitcast<f32>(sign); }
    let numerator = magnitude(bits);
    let divisor = magnitude(bitcast<u32>(y));
    let a = numerator.significand;
    let b = divisor.significand;
    let exponent = numerator.exponent - divisor.exponent;
    if exponent < -150 { return bitcast<f32>(sign); }
    if exponent > 128 { return bitcast<f32>(sign | 0x7f800000u); }

    let reciprocal = rounded(1.0 / b);
    let estimate = rounded(a * reciprocal);
    var q = rounded(fma(fma(-estimate, b, a), reciprocal, estimate));
    var candidate = bitcast<u32>(q) + (u32(exponent) << 23u);
    let tiny = exponent < -126 || (exponent == -126 && a < b);
    if tiny {
        // Quantize directly to 2^-149 units. Reconstruct the candidate
        // on the normalized scale before deciding which neighbor wins.
        candidate = u32(round(ldexp(q, exponent + 149)));
        q = ldexp(f32(candidate), -149 - exponent);
    }
    // Compare the signed remainder with b times half the distance to the
    // adjacent float. Dividing the remainder can round it onto a midpoint.
    let residual = rounded(fma(-q, b, a));
    let lower = residual < 0.0;
    var half_spacing = select(0x1p-24f, 0x1p-25f, q < 1.0 || (q == 1.0 && lower));
    if tiny { half_spacing = ldexp(1.0, -150 - exponent); }
    let threshold = rounded(b * half_spacing);
    let tie = abs(residual) == threshold && (candidate & 1u) != 0u;
    if abs(residual) > threshold || tie {
        candidate = select(candidate + 1u, candidate - 1u, lower);
    }
    return bitcast<f32>(sign | min(candidate, 0x7f800000u));
}

// The reference evaluates exp2/log2 in f64 before casting. Use compensated
// Horner evaluation on the reduced interval. Each pair holds the nearest
// float and the remaining low part. |c.x| >= |x * p.x| in both series, so
// FastTwoSum recovers the addition residual and fma recovers the product's.
fn horner_step(x: f32, p: vec2f, c: vec2f) -> vec2f {
    let product = rounded(x * p.x);
    let high = rounded(c.x + product);
    let error = rounded(product - rounded(high - c.x)) + fma(x, p.x, -product);
    return vec2f(high, fma(x, p.y, c.y + error));
}

// (2^x - 1) / x, |x| <= 1/2, coefficients ln(2)^k / k! starting at k=1.
const EXP2_SERIES = array(
    vec2f(0.6931471825, -1.904654323e-9),
    vec2f(0.2402265072, -2.277889544e-10),
    vec2f(0.05550410971, -1.045633365e-9),
    vec2f(0.00961812865, 4.577380541e-10),
    vec2f(0.001333355787, 2.743267766e-11),
    vec2f(0.0001540352969, 7.060626552e-12),
    vec2f(1.525273365e-5, 1.572842419e-13),
    vec2f(1.321548666e-6, 1.295882525e-14),
    vec2f(1.017808628e-7, -2.756557752e-15),
    vec2f(7.054911766e-9, -1.450902265e-16),
    vec2f(4.445538382e-10, -1.099878724e-17));

fn linear_exposure(exposure: f32) -> f32 {
    if exposure == 0.0 { return 1.0; }
    if exposure <= -150.0 { return 0.0; }
    if exposure >= 128.0 { return bitcast<f32>(0x7f800000u); }
    let exponent = round(exposure);
    let x = rounded(exposure - exponent);
    var p = EXP2_SERIES[10];
    for (var k = 9; k >= 0; k--) {
        p = horner_step(x, p, EXP2_SERIES[k]);
    }

    // Keep the exact residual of 1 + product separate from the product
    // tail. Adding them in f32 can erase which side of a midpoint we are
    // on, turning a nonzero exposure regularizer into zero or vice versa.
    let product = rounded(x * p.x);
    var high = rounded(1.0 + product);
    let tail = rounded(fma(x, p.y, fma(x, p.x, -product)));
    let half_normal = select(0x1p-24f, 0x1p-25f, x < 0.0);
    var half_ulp = half_normal;
    var bits = bitcast<u32>(high);
    if exposure < -126.0 {
        // Round directly to a multiple of 2^-149. First rounding to a
        // normal mantissa would introduce a second midpoint decision.
        let shift = 149 + i32(exponent);
        bits = u32(round(ldexp(high, shift)));
        high = ldexp(f32(bits), -shift);
        half_ulp = ldexp(0.5, -shift);
    }
    let residual = rounded(product - rounded(high - 1.0));

    // The spacing below 1 is half that above 1. Measure the distance to
    // the nearer midpoint before applying the tail. The CPU rounds to f64
    // first, so within half a double ulp of the midpoint the subsequent
    // f32 conversion chooses the even significand.
    let lower = residual + tail < 0.0;
    let gap = rounded(half_ulp + select(-residual, residual, lower));
    let beyond = rounded(select(tail, -tail, lower) - gap);
    let half_double_ulp = half_normal * 0x1p-29;
    let tie = abs(beyond) <= half_double_ulp;
    let use_neighbor = beyond > half_double_ulp || (tie && (bits & 1u) != 0u);
    let neighbor = select(bits + 1u, bits - 1u, lower);
    let mantissa = bitcast<f32>(select(bits, neighbor, use_neighbor));
    if exposure < -126.0 { return mantissa; }
    return rounded(ldexp(mantissa, i32(exponent)));
}

fn smooth_grad(x: f32, beta: f32) -> f32 {
    if abs(x) < beta { return quotient(x, beta); }
    return select(-1.0, 1.0, x > 0.0);
}

// log2(1+x)/x, coefficients (-1)^(k+1) / (k * ln(2)), starting at k=1.
const LOG2_SERIES = array(
    vec2f(1.442695022, 1.925962989e-8),
    vec2f(-0.7213475108, -9.629814945e-9),
    vec2f(0.4808983505, -3.514230795e-9),
    vec2f(-0.3606737554, -4.814907473e-9),
    vec2f(0.2885390222, -1.402946748e-8),
    vec2f(-0.2404491752, 1.757115398e-9),
    vec2f(0.2060992867, 4.880113036e-9),
    vec2f(-0.1803368777, -2.407453736e-9),
    vec2f(0.1602994502, -1.171410274e-9),
    vec2f(-0.1442695111, 7.014733738e-9),
    vec2f(0.1311540902, 4.460177477e-9),
    vec2f(-0.1202245876, 8.785576988e-10),
    vec2f(0.1109765396, 2.05463159e-9));

fn exposure_mean_grad(m: f32) -> f32 {
    // Outside this interval |log2(m)| > 0.1 and smooth L1 is saturated.
    if m < 0.92 { return -1.0; }
    if m > 1.08 { return 1.0; }
    let x = rounded(m - 1.0);
    var p = LOG2_SERIES[12];
    for (var k = 11; k >= 0; k--) {
        p = horner_step(x, p, LOG2_SERIES[k]);
    }
    return smooth_grad(rounded(fma(x, p.x, x * p.y)), 0.1);
}

fn rounded_dot(a: vec2f, b: vec2f) -> f32 {
    return ppisp_add(ppisp_product(a.x, b.x), ppisp_product(a.y, b.y));
}

fn latent_grad(sum: f32, nf: f32) -> f32 {
    let grad = smooth_grad(quotient(sum, nf), 0.005);
    return quotient(ppisp_product(params.matrix_x.x, grad), 8.0 * nf);
}

// Metal may flush subnormal inputs. Express small nonnegative values in
// units of 2^-149 using their bits, since 2^149 itself overflows f32.
fn tiny_units(bits: u32) -> f32 {
    if bits < 0x800000u { return f32(bits); }
    return bitcast<f32>(bits + (149u << 23u));
}

fn add_units(bits: u32, increment: f32) -> u32 {
    let units = rounded(tiny_units(bits) + increment);
    if units < 0x1p23 { return u32(units); }
    return bitcast<u32>(units) - (149u << 23u);
}

// A sum or a grid difference can be subnormal even when both inputs are
// normal. Their signed unit counts share one scale and round once per add.
fn ppisp_add(a: f32, b: f32) -> f32 {
    let x = bitcast<u32>(a) & 0x7fffffffu;
    let y = bitcast<u32>(b) & 0x7fffffffu;
    if max(x, y) >= bitcast<u32>(0x1p-100f) { return rounded(a + b); }
    // Metal can fold +0 + (-0) to -0. Only two negative zeros sum to -0.
    if (x | y) == 0u { return bitcast<f32>(bitcast<u32>(a) & bitcast<u32>(b)); }
    let u = tiny_units(x);
    let v = tiny_units(y);
    let sum = rounded(select(u, -u, bitcast<i32>(a) < 0) + select(v, -v, bitcast<i32>(b) < 0));
    return bitcast<f32>(add_units(0u, abs(sum)) | (bitcast<u32>(sum) & 0x80000000u));
}

fn ppisp_difference(a: f32, b: f32) -> f32 {
    return ppisp_add(a, bitcast<f32>(bitcast<u32>(b) ^ 0x80000000u));
}

// Round a product to integral subnormal units before adding or dividing.
// Use the product residual when the f32 multiplication lands on a tie.
fn unit_product(a: f32, b: f32) -> f32 {
    let units = rounded(a * b);
    if units >= 0x1p23 { return units; }
    let nearest = round(units);
    if abs(units - nearest) == 0.5 {
        let residual = fma(a, b, -units);
        if residual > 0.0 { return ceil(units); }
        if residual < 0.0 { return floor(units); }
    }
    return nearest;
}

// A tiny product can be amplified by the weight or the next division.
// Preserve each CPU rounding boundary, including a tie at MIN_POSITIVE.
fn ppisp_product(a: f32, b: f32) -> f32 {
    let x = bitcast<u32>(a) & 0x7fffffffu;
    let y = bitcast<u32>(b) & 0x7fffffffu;
    if max(x, y) >= 0x7f800000u || (min(x, y) >= 0x800000u && (x >> 23u) + (y >> 23u) >= 128u) {
        return rounded(a * b);
    }
    let sign = (bitcast<u32>(a) ^ bitcast<u32>(b)) & 0x80000000u;
    if min(x, y) == 0u { return bitcast<f32>(sign); }
    let left = magnitude(x);
    let right = magnitude(y);
    let exponent = left.exponent + right.exponent;
    if exponent < -151 { return bitcast<f32>(sign); }
    if exponent < -126 {
        let units = unit_product(ldexp(left.significand, exponent + 149), right.significand);
        return bitcast<f32>(sign | u32(units));
    }
    let product = rounded(left.significand * right.significand);
    return bitcast<f32>(sign | (bitcast<u32>(product) + (u32(exponent) << 23u)));
}

fn exposure_ratio(weighted: f32, linear: f32, denominator: f32) -> f32 {
    return quotient(ppisp_product(weighted, linear), denominator);
}

fn ppisp_regularizer(i: u32) -> f32 {
    let n = params.image.x;
    let nf = f32(n);
    let ch = i % 9u;
    if ch == 0u {
        let weight = params.background.w;
        if bitcast<i32>(weight) <= 0 { return 0.0; }
        let arithmetic = params.matrix_x.y != 0.0;
        var sum = 0.0;
        for (var slot = 0u; slot < n; slot++) {
            let x = table[4u + slot * 9u];
            let value = select(x, linear_exposure(x), arithmetic);
            sum = ppisp_add(sum, value);
        }
        // Finite exposures can overflow exp2 or its sum. With an infinite
        // denominator the CPU adds zero or skips a non-finite regularizer.
        // The optimizer still validates the actual input and adjoint.
        if arithmetic && classify(bitcast<u32>(sum), false) != 0u { return 0.0; }
        let mean = quotient(sum, nf);
        if !arithmetic { return quotient(ppisp_product(weight, smooth_grad(mean, 0.1)), nf); }
        let m = max(mean, 1e-20);
        let weighted = ppisp_product(weight, exposure_mean_grad(m));
        let linear = linear_exposure(table[4u+i]);
        return finite_or_zero(exposure_ratio(weighted, linear, rounded(nf * m)));
    }
    if bitcast<i32>(params.matrix_x.x) <= 0 { return 0.0; }
    let pair = (ch - 1u) / 2u;
    let block = array(PPISP_BLUE, PPISP_RED, PPISP_GREEN, PPISP_GRAY)[pair];
    var sum = vec2<f32>(0.0);
    for (var slot = 0u; slot < n; slot++) {
        let base = 5u + slot * 9u + pair * 2u;
        let color = vec2f(table[base], table[base+1u]);
        sum.x = ppisp_add(sum.x, rounded_dot(transpose(block)[0], color));
        sum.y = ppisp_add(sum.y, rounded_dot(transpose(block)[1], color));
    }
    let d = vec2f(latent_grad(sum.x, nf), latent_grad(sum.y, nf));
    return rounded_dot(block[(ch - 1u) % 2u], d);
}

// Preserve the signed FP32 difference before scaling. In particular, even
// two normal neighbors can differ by a single subnormal unit.
fn add_tv_neighbor(sum: f32, center: f32, neighbor: f32, scale: f32) -> f32 {
    if bitcast<u32>(center) == bitcast<u32>(neighbor) { return sum; }
    let delta = ppisp_difference(center, neighbor);
    return ppisp_add(sum, ppisp_product(delta, scale));
}

fn grid_regularizer(i: u32, cell: u32) -> f32 {
    let shape = params.grid.xyz;
    if bitcast<i32>(params.background.z) <= 0 { return 0.0; }
    let x = table[4u+i];
    var pos = cell;
    var stride = 9u;
    var g = 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
        let width = shape[axis];
        if width > 1u {
            let scale = params.matrix_y[axis];
            if pos % width > 0u { g = add_tv_neighbor(g, x, table[4u+i-stride], scale); }
            if pos % width + 1u < width { g = add_tv_neighbor(g, x, table[4u+i+stride], scale); }
        }
        stride *= width;
        pos /= width;
    }
    // The CPU skips the entire TV contribution if the ordered sum over
    // this cell and channel is non-finite. Keep the image adjoint separate.
    return finite_or_zero(g);
}

fn adagrad_sum(a: f32, g: f32) -> u32 {
    let bits = bitcast<u32>(a);
    if g == 0.0 { return bits; }
    // Above 2^-100 a subnormal addend is smaller than half an ulp.
    if bits < bitcast<u32>(0x1p-100f) && abs(g) < 0x1p-50 {
        let square = unit_product(rounded(g * 0x1p74), rounded(g * 0x1p75));
        return add_units(bits, square);
    }
    return bitcast<u32>(rounded(a + rounded(g*g)));
}

// Tests specialize a separate dispatch to inspect the merged gradient even
// when a nonzero AdaGrad history hides g*g below the accumulator's last bit.
override CAPTURE_APPEARANCE_GRADIENT: u32 = 0u;

// Optimizer bindings: source = status + active-slot adjoints, table = committed
// status + parameters + sums of squares. Output is the unpublished next slot.
@compute @workgroup_size(64)
fn appearance_adagrad(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let i = linear_group(group, dimensions) * 64u + lane;
    let total = params.image.z;
    if i >= total { return; }
    let pp = params.image.y;
    var g = 0.0;
    var lr = params.background.x;
    if i < pp {
        if i / 9u == params.offsets.x { g = bitcast<f32>(source[4u+i%9u]); }
        g = ppisp_add(g, ppisp_regularizer(i));
    } else {
        let row = (i - pp) % params.grid.w;
        if (i - pp) / params.grid.w == params.offsets.y {
            g = bitcast<f32>(source[4u+params.offsets.z+row]);
        }
        g = ppisp_add(g, grid_regularizer(i, row / 9u));
        lr = params.background.y;
    }
    let x = table[4u+i];
    let a = table[4u+total+i];
    var next = x;
    var accum = bitcast<u32>(a);
    if bitcast<i32>(lr) > 0 && (bitcast<u32>(g) & 0x7fffffffu) != 0u {
        accum = adagrad_sum(a, g);
        var norm = sqrt(bitcast<f32>(accum));
        if accum > 0u && accum < 0x800000u {
            norm = sqrt(0.5 * f32(accum)) * 0x1p-74;
        }
        let denominator = rounded(norm + 1e-15);
        let step = quotient(ppisp_product(lr, g), denominator);
        next = ppisp_difference(x, step);
    }
    if (classify(bitcast<u32>(x), false) | classify(bitcast<u32>(g), false)
        | classify(bitcast<u32>(next), false) | classify(accum, false)) != 0u {
        atomicMin(&output.status[1], i);
    }
    output.words[i] = bitcast<u32>(select(next, g, CAPTURE_APPEARANCE_GRADIENT != 0u));
    output.words[total+i] = accum;
}

fn grid_channels() -> u32 {
    return params.grid.x * params.grid.y * params.grid.z * 9u;
}

fn add_grid_gradient(index: u32, delta: f32, pixel: u32) {
    if delta == 0.0 || classify(bitcast<u32>(delta), false) != 0u { return; }
    var previous = atomicLoad(&grid_gradients[index]);
    for (var attempt = 0u; attempt < 1024u; attempt++) {
        let next = bitcast<u32>(bitcast<f32>(previous) + delta);
        if classify(next, false) != 0u { break; }
        let exchange = atomicCompareExchangeWeak(&grid_gradients[index], previous, next);
        if exchange.exchanged { return; }
        previous = exchange.old_value;
    }
    atomicMin(&output.status[1], 3u * pixel);
}

@compute @workgroup_size(64)
fn grid_vjp_pixels(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let index = linear_group(group, dimensions);
    accumulate_grid(index * 64u + lane, index);
}

// Preserve contiguous RGB reads. Spread neighbouring CAS updates over existing shards.
@compute @workgroup_size(8, 8)
fn grid_vjp_8(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let pixel = linear_group(group, dimensions) * 64u + lane;
    accumulate_grid(pixel, pixel);
}

@compute @workgroup_size(16, 16)
fn grid_vjp_16(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let pixel = linear_group(group, dimensions) * 256u + lane;
    accumulate_grid(pixel, pixel);
}

fn accumulate_grid(pixel: u32, shard_key: u32) {
    if pixel >= params.image.z { return; }
    let offset = params.offsets.x + 3u * pixel;
    let gradient = load_output_rgb(offset);
    if all(gradient == vec3<f32>(0.0)) { return; }
    var rgb: vec3<f32>;
    if params.offsets.y != 0u {
        rgb = load_output_rgb(params.offsets.y + 3u * pixel);
    } else {
        rgb = pre_grid(load_raw16(pixel), transmittance_at(pixel), pixel);
    }
    let sample = grid_sample(pixel, rgb);
    let coefficients = grid_coefficients(sample);
    let adjoint = ppisp_vjp(rgb, coefficients, gradient);
    let parameter_grad = ppisp_parameter_vjp(coefficients, adjoint.exposure, adjoint.homography);
    let shard_base = (shard_key % params.grid.w) * grid_channels();
    var gray_grad = 0.0;
    for (var corner = 0u; corner < 8u; corner++) {
        let high = vec3<bool>((corner & 1u) != 0u, (corner & 2u) != 0u, (corner & 4u) != 0u);
        let weights = select(vec3<f32>(1.0) - sample.fraction, sample.fraction, high);
        let xy_weight = weights.x * weights.y;
        let weight = xy_weight * weights.z;
        let table_base = sample.corners[corner];
        let grad_base = shard_base + table_base - params.offsets.z;
        var gray_partial = 0.0;
        for (var channel = 0u; channel < 9u; channel++) {
            let delta = parameter_grad[channel];
            add_grid_gradient(grad_base + channel, weight * delta, pixel);
            gray_partial += table[table_base + channel] * delta;
        }
        gray_grad += select(-xy_weight, xy_weight, high.z) * f32(params.grid.z - 1u) * gray_partial;
    }
    if sample.gray_raw < 0.0 || sample.gray_raw > 1.0 { gray_grad = 0.0; }
    let grad = adjoint.rgb + vec3<f32>(0.299, 0.587, 0.114) * gray_grad;
    store_rgb(offset, vec3<f32>(finite_or_zero(grad.x), finite_or_zero(grad.y), finite_or_zero(grad.z)));
}

@compute @workgroup_size(64)
fn grid_vjp_reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let channel = id.x;
    if channel >= grid_channels() { return; }
    var sum = 0.0;
    for (var shard = 0u; shard < params.grid.w; shard++) {
        sum += bitcast<f32>(atomicLoad(&grid_gradients[shard * grid_channels() + channel]));
    }
    if classify(bitcast<u32>(sum), false) != 0u {
        atomicMin(&output.status[1], 0u);
    }
    atomicStore(&grid_gradients[channel], bitcast<u32>(sum));
}

const PPISP_ADJOINT_WORDS = 10u;
var<workgroup> ppisp_partial: array<array<f32, PPISP_ADJOINT_WORDS>, 64>;
var<workgroup> ppisp_global: array<f32, PPISP_ADJOINT_WORDS>;

@compute @workgroup_size(64)
fn ppisp_vjp_pixels(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>) {
    let group_index = linear_group(group, dimensions);
    let pixel = group_index * 64u + lane;
    var partial: array<f32, PPISP_ADJOINT_WORDS>;
    if pixel < params.image.z {
        let offset = params.offsets.x + 3u * pixel;
        let background = background_at(pixel);
        let rgb = load_raw16(pixel) + transmittance_at(pixel) * background;
        var grad = load_output_rgb(offset);
        if any(grad != vec3<f32>(0.0)) {
            var adjoint: PpispAdjoint;
            if enabled(PPISP) && enabled(PPISP_AFTER_ENCODE) {
                adjoint = ppisp_vjp(select(rgb, encode(rgb), enabled(ENCODE)), ppisp_coefficients(), grad);
                grad = adjoint.rgb;
            }
            if enabled(ENCODE) {
                var pre_encode = rgb;
                if enabled(PPISP) && !enabled(PPISP_AFTER_ENCODE) {
                    pre_encode = apply_ppisp(rgb, ppisp_coefficients());
                }
                grad = encode_vjp(pre_encode, grad);
            }
            if enabled(PPISP) && !enabled(PPISP_AFTER_ENCODE) {
                adjoint = ppisp_vjp(rgb, ppisp_coefficients(), grad);
                grad = adjoint.rgb;
            }
            if enabled(PPISP) {
                partial[0] = finite_or_zero(adjoint.exposure);
                for (var component = 0u; component < 9u; component++) {
                    partial[1u + component] = finite_or_zero(adjoint.homography[component / 3u][component % 3u]);
                }
            }
        }
        if params.background.w != 0.0 {
            grad += params.background.w * (min(rgb, vec3<f32>(0.0)) + max(rgb - 1.0, vec3<f32>(0.0)));
        }
        store_rgb(offset, grad);
        output.words[params.offsets.x + 3u * params.image.z + pixel - 4u] = bitcast<u32>(dot(grad, background));
    }
    ppisp_partial[lane] = partial;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if lane < stride {
            for (var component = 0u; component < PPISP_ADJOINT_WORDS; component++) {
                ppisp_partial[lane][component] += ppisp_partial[lane + stride][component];
            }
        }
        workgroupBarrier();
    }
    if lane == 0u && group_index < (params.image.z + 63u) / 64u {
        let partial_base = params.offsets.x + 4u * params.image.z + group_index * PPISP_ADJOINT_WORDS - 4u;
        for (var component = 0u; component < PPISP_ADJOINT_WORDS; component++) {
            output.words[partial_base + component] = bitcast<u32>(ppisp_partial[0][component]);
        }
    }
}

@compute @workgroup_size(64)
fn ppisp_vjp_reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let component = id.x;
    let groups = (params.image.z + 63u) / 64u;
    let partial_base = params.offsets.x + 4u * params.image.z - 4u;
    let reduced_base = partial_base + groups * PPISP_ADJOINT_WORDS;
    if component < PPISP_ADJOINT_WORDS {
        var sum = 0.0;
        for (var group = 0u; group < groups; group++) {
            sum += bitcast<f32>(output.words[partial_base + group * PPISP_ADJOINT_WORDS + component]);
        }
        ppisp_global[component] = sum;
        output.words[reduced_base + component] = bitcast<u32>(sum);
    }
    workgroupBarrier();
    if component == 0u {
        let grad_h = mat3x3<f32>(vec3<f32>(ppisp_global[1], ppisp_global[2], ppisp_global[3]),
            vec3<f32>(ppisp_global[4], ppisp_global[5], ppisp_global[6]),
            vec3<f32>(ppisp_global[7], ppisp_global[8], ppisp_global[9]));
        let grad = ppisp_parameter_vjp(ppisp_coefficients(), ppisp_global[0], grad_h);
        for (var channel = 0u; channel < 9u; channel++) {
            output.words[reduced_base + PPISP_ADJOINT_WORDS + channel] = bitcast<u32>(grad[channel]);
        }
    }
}
