struct Params {
    min_bits: u32,
    max_bits: u32,
    rows: u32,
    first_key: u32,
    end_key: u32,
    tail_mask: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<u32>;
@group(0) @binding(1) var<storage, read> visible: array<u32>;
@group(0) @binding(2) var<storage, read_write> words: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

fn sigmoid(logit: f32) -> f32 {
    if (logit >= 0.0) {
        return 1.0 / (1.0 + exp(-logit));
    }
    let e = exp(logit);
    if (e < 1.17549435e-38) { return 0.0; }
    return e / (1.0 + e);
}

fn matches(bits: u32) -> bool {
    // Positive f32 encodings have integer order, including tiny thresholds
    // that Metal would flush if compared as floats.
    let lower = params.min_bits - min(params.min_bits, 4u);
    let upper = min(params.max_bits + 4u, 0x3f800000u);
    // Classify NaNs and infinities before any fast-math operation.
    if ((bits & 0x7fffffffu) >= 0x7f800000u) {
        if (bits == 0x7f800000u) { return upper == 0x3f800000u; }
        return lower == 0u;
    }
    let opacity = bitcast<u32>(sigmoid(bitcast<f32>(bits)));
    // Near a cutoff, even one bit of exp error can reverse the decision.
    // The guard selects an exact logit comparison, never extra tolerance.
    // Also cover the discontinuity where subnormal exponentials become zero.
    let guard = 256u;
    if (opacity <= 0x00800000u + guard ||
        max(lower, opacity) - min(lower, opacity) <= guard ||
        max(upper, opacity) - min(upper, opacity) <= guard) {
        var key = bits ^ 0x80000000u;
        if ((bits & 0x80000000u) != 0u) { key = ~bits; }
        return key >= params.first_key && key < params.end_key;
    }
    return opacity >= lower && opacity <= upper;
}

@compute @workgroup_size(64)
fn select(@builtin(global_invocation_id) gid: vec3u) {
    let row = gid.x;
    if (row >= params.rows || visible[row] == 0u) { return; }
    if (matches(logits[row])) {
        atomicOr(&words[row / 32u], 1u << (row % 32u));
    }
}
