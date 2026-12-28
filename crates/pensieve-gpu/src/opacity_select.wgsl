struct Params {
    min_opacity: f32,
    max_opacity: f32,
    rows: u32,
    _pad0: u32,
    tail_mask: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> visible: array<u32>;
@group(0) @binding(2) var<storage, read_write> words: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

fn lower_bound(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    return bitcast<f32>(bits - min(bits, 4u));
}

fn upper_bound(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    return bitcast<f32>(min(bits + 4u, 0x3f800000u));
}

fn sigmoid(logit: f32) -> f32 {
    // WGSL's NaN comparisons are false, so scrub it explicitly before the
    // stable nonnegative/negative branches. Infinities retain their limits.
    let bits = bitcast<u32>(logit);
    let exponent = bits & 0x7f800000u;
    let mantissa = bits & 0x007fffffu;
    if (exponent == 0x7f800000u && mantissa != 0u) { return 0.0; }
    if ((bits & 0x80000000u) == 0u) {
        return 1.0 / (1.0 + exp(-logit));
    }
    let e = exp(logit);
    // Canonicalize subnormal exponentials to the Metal fast-math zero.
    if (e < 1.17549435e-38) { return 0.0; }
    return e / (1.0 + e);
}

@compute @workgroup_size(64)
fn select(@builtin(global_invocation_id) gid: vec3u) {
    let row = gid.x;
    if (row >= params.rows || visible[row] == 0u) { return; }
    let opacity = sigmoid(logits[row]);
    if (opacity >= lower_bound(params.min_opacity) && opacity <= upper_bound(params.max_opacity)) {
        atomicOr(&words[row / 32u], 1u << (row % 32u));
    }
}
