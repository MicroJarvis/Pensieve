struct Params {
    target_color: vec4f,
    camera: vec4f,
    threshold_squared: f32,
    tolerance: f32,
    degree: u32,
    color_space: u32,
    rows: u32,
    sh_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> transforms: array<f32>;
@group(0) @binding(1) var<storage, read> sh: array<f32>;
@group(0) @binding(2) var<storage, read> visible: array<u32>;
@group(0) @binding(3) var<storage, read_write> words: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> params: Params;

fn is_finite_f32(value: f32) -> bool {
    return !(value != value) && abs(value) <= 3.40282347e+38;
}

fn finite_clamp(value: f32) -> f32 {
    if !is_finite_f32(value) { return 0.0; }
    return clamp(value, -100.0, 100.0);
}

fn normalize_or_z(x: vec3f) -> vec3f {
    let l2 = dot(x, x);
    if !is_finite_f32(l2) || l2 == 0.0 { return vec3f(0.0, 0.0, 1.0); }
    return x * inverseSqrt(l2);
}

fn coeff(row: u32, index: u32, channel: u32) -> f32 {
    let base = row * params.sh_count * 3u + index * 3u + channel;
    return sh[base];
}

fn add_coeff(color: ptr<function, vec3f>, row: u32, index: u32, basis: f32) {
    *color += vec3f(coeff(row, index, 0u), coeff(row, index, 1u), coeff(row, index, 2u)) * basis;
}

fn linear_to_srgb(value: f32) -> f32 {
    if value >= 1.0 { return 1.0; }
    if value <= 0.0031308 { return clamp(12.92 * value, 0.0, 1.0); }
    return clamp(1.055 * pow(value, 1.0 / 2.4) - 0.055, 0.0, 1.0);
}

@compute @workgroup_size(64)
fn select(@builtin(global_invocation_id) gid: vec3u) {
    let row = gid.x;
    if row >= params.rows || visible[row] == 0u { return; }
    let mean = vec3f(transforms[row * 10u], transforms[row * 10u + 1u], transforms[row * 10u + 2u]);
    let v = normalize_or_z(mean - params.camera.xyz);
    var color = vec3f(coeff(row, 0u, 0u), coeff(row, 0u, 1u), coeff(row, 0u, 2u)) * 0.2820948;
    if params.degree >= 1u {
        add_coeff(&color, row, 1u, -0.4886025 * v.y);
        add_coeff(&color, row, 2u, 0.4886025 * v.z);
        add_coeff(&color, row, 3u, -0.4886025 * v.x);
    }
    if params.degree >= 2u {
        let z2 = v.z * v.z;
        let f0b = -1.0925485 * v.z;
        let f1a = 0.54627424;
        let fc1 = v.x * v.x - v.y * v.y;
        let fs1 = 2.0 * v.x * v.y;
        add_coeff(&color, row, 4u, f1a * fs1);
        add_coeff(&color, row, 5u, f0b * v.y);
        add_coeff(&color, row, 6u, 0.9461747 * z2 - 0.31539157);
        add_coeff(&color, row, 7u, f0b * v.x);
        add_coeff(&color, row, 8u, f1a * fc1);
        if params.degree >= 3u {
            let f0c = -2.285229 * z2 + 0.4570458;
            let f1b = 1.4453057 * v.z;
            let f2a = -0.5900436;
            let fc2 = v.x * fc1 - v.y * fs1;
            let fs2 = v.x * fs1 + v.y * fc1;
            add_coeff(&color, row, 9u, f2a * fs2);
            add_coeff(&color, row, 10u, f1b * fs1);
            add_coeff(&color, row, 11u, f0c * v.y);
            add_coeff(&color, row, 12u, v.z * (1.8658817 * z2 - 1.119529));
            add_coeff(&color, row, 13u, f0c * v.x);
            add_coeff(&color, row, 14u, f1b * fc1);
            add_coeff(&color, row, 15u, f2a * fc2);
        }
    }
    var output = vec3f(0.0);
    for (var channel = 0u; channel < 3u; channel++) {
        var value = color[channel] + 0.5;
        value = finite_clamp(value);
        value = clamp(value, 0.0, 1.0);
        if params.color_space == 1u { value = linear_to_srgb(value); }
        output[channel] = value;
    }
    let delta = output - params.target_color.xyz;
    let distance_squared = dot(delta, delta);
    if distance_squared <= params.threshold_squared + params.tolerance {
        atomicOr(&words[row / 32u], 1u << (row % 32u));
    }
}
