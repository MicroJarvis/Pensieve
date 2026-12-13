// spirula-shader: native-loss-images version: 1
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

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.x;
    if pixel >= params.count {
        return;
    }
    let appearance = params.appearance_offset != 0u;
    let source = select(8u * pixel, params.appearance_offset + 3u * pixel, appearance);
    let target_offset = 3u * pixel;
    let row = params.header_words + params.stride_words * pixel;
    var valid = true;
    for (var channel = 0u; channel < 3u; channel++) {
        let prediction = render[source + channel];
        let target_word = reference[target_offset + channel];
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
