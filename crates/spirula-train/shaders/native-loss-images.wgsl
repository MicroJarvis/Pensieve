// spirula-shader: native-loss-images version: 3
struct Params {
    count: u32,
    header_words: u32,
    stride_words: u32,
    appearance_offset: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> render: array<u32>;
@group(0) @binding(2) var<storage, read_write> packed: array<u32>;
@group(0) @binding(3) var<storage, read> reference: array<u32>;

fn finite(word: u32) -> bool {
    return (word & 0x7f800000u) != 0x7f800000u;
}

fn rgb8_byte(start: u32, offset: u32) -> u32 {
    return (reference[start + offset / 4u] >> (8u * (offset % 4u))) & 255u;
}

fn srgb_encode(value: f32) -> f32 {
    if value < 0.0031308 { return 12.92 * value; }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

fn hable(x: f32) -> f32 {
    return (x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06) - 0.02 / 0.30;
}

fn encode(x: f32, transfer: u32) -> f32 {
    if transfer == 3u {
        let t = max(x - 0.004, 0.0);
        return (t * (6.2 * t + 0.5)) / (t * (6.2 * t + 1.7) + 0.06);
    }
    var t = max(x, 0.0);
    if transfer == 2u {
        t = min((t * (2.51 * t + 0.03)) / (t * (2.43 * t + 0.59) + 0.14), 1.0);
    } else if transfer == 4u {
        t = min(hable(t) / hable(11.2), 1.0);
    } else if transfer == 1u {
        t = min(t, 1.0);
    }
    return srgb_encode(t);
}

fn matrix_row(offset: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(reference[offset], reference[offset + 1u], reference[offset + 2u]));
}

fn target_rgb8(offset: u32) -> vec3<u32> {
    let source = reference[0];
    let start = select(16u, 16u + 256u, source == 1u);
    let bytes = vec3<u32>(rgb8_byte(start, offset), rgb8_byte(start, offset + 1u),
        rgb8_byte(start, offset + 2u));
    let rgb = vec3<f32>(bytes);
    if source == 0u { return bitcast<vec3<u32>>(rgb / 255.0); }
    var linear = rgb * (1.0 / 255.0);
    if source == 1u {
        linear = bitcast<vec3<f32>>(vec3<u32>(reference[16u + bytes.x],
            reference[16u + bytes.y], reference[16u + bytes.z]));
    }
    let transfer = reference[1];
    return bitcast<vec3<u32>>(vec3<f32>(encode(dot(matrix_row(4u), linear), transfer),
        encode(dot(matrix_row(8u), linear), transfer), encode(dot(matrix_row(12u), linear), transfer)));
}

fn pack_pixel(pixel: u32, rgb8: bool) {
    if pixel >= params.count {
        return;
    }
    let appearance = params.appearance_offset != 0u;
    let source = select(8u * pixel, params.appearance_offset + 3u * pixel, appearance);
    let target_offset = 3u * pixel;
    let row = params.header_words + params.stride_words * pixel;
    var truth: vec3<u32>;
    if rgb8 {
        truth = target_rgb8(target_offset);
    } else {
        truth = vec3<u32>(reference[target_offset], reference[target_offset + 1u], reference[target_offset + 2u]);
    }
    var valid = true;
    for (var channel = 0u; channel < 3u; channel++) {
        let prediction = render[source + channel];
        let target_word = truth[channel];
        valid = valid && finite(prediction) && finite(target_word);
        packed[row + channel] = prediction;
        packed[row + 3u + channel] = target_word;
    }
    if !appearance {
        let transmittance = bitcast<f32>(render[source + 3u]);
        let expected = render[source + 4u];
        let median = render[source + 5u];
        valid = valid && render[source + 6u] == 0u && transmittance >= 0.0 && transmittance <= 1.0
            && finite(expected) && bitcast<f32>(expected) >= 0.0
            && finite(median) && bitcast<f32>(median) >= 0.0;
    }
    packed[row + 6u] = select(0u, 1u, valid);
    for (var word = 7u; word < params.stride_words; word++) {
        packed[row + word] = 0u;
    }
}

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    pack_pixel(id.x, false);
}

@compute @workgroup_size(64)
fn pack_rgb8(@builtin(global_invocation_id) id: vec3<u32>) {
    pack_pixel(id.x, true);
}
