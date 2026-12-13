// spirula-shader: native-pixel-adjoint version: 1
struct Params {
    count: u32,
    summary_words: u32,
    score_mode: u32,
    flags: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> summary: array<u32>;
@group(0) @binding(3) var<storage, read_write> gradients: array<f32>;
var<workgroup> sums: array<vec4<f32>, 64>;
var<workgroup> ssim_sums: array<vec4<f32>, 64>;

fn value(word: u32) -> f32 {
    return bitcast<f32>(source[word]);
}

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn finite_rgb(rgb: vec3<f32>) -> bool {
    return finite(rgb.x) && finite(rgb.y) && finite(rgb.z);
}

fn ssim_summary_base() -> u32 {
    return select(0u, params.summary_words, (params.flags & 4u) != 0u);
}

fn stores_score_map() -> bool {
    return (params.flags & 8u) == 0u;
}

fn reduce(lane: u32, group: u32, base: u32, contribution: vec4<f32>) {
    sums[lane] = contribution;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride {
            sums[lane] += sums[lane + stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let offset = base + 4u * group;
        let total = bitcast<vec4<u32>>(sums[0]);
        summary[offset] = total.x;
        summary[offset + 1u] = total.y;
        summary[offset + 2u] = total.z;
        summary[offset + 3u] = total.w;
    }
}

@compute @workgroup_size(64)
fn rgb(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let pixel = id.x;
    var contribution = vec4<f32>(0.0);
    if pixel < params.count {
        let row = pixel * 6u;
        let loss = value(row);
        let mse = value(row + 1u);
        let gradient = vec3<f32>(value(row + 3u), value(row + 4u), value(row + 5u));
        let valid = source[row + 2u] == 1u && finite(loss) && loss >= 0.0
            && mse >= 0.0 && mse <= 1.0 && finite_rgb(gradient);
        contribution = vec4<f32>(loss, mse, 0.0, select(1.0, 0.0, valid));
        let output = 8u * pixel;
        let normalized = select(gradient / f32(params.count), gradient, (params.flags & 1u) != 0u);
        gradients[output] = normalized.x;
        gradients[output + 1u] = normalized.y;
        gradients[output + 2u] = normalized.z;
        for (var word = 3u; word < 8u; word++) {
            gradients[output + word] = 0.0;
        }
        if params.score_mode == 1u {
            let score_base = params.summary_words + ssim_summary_base();
            if stores_score_map() { summary[score_base + pixel] = source[row]; }
            gradients[output + 5u] = loss;
        }
    }
    reduce(lane, group.x, 0u, contribution);
}

@compute @workgroup_size(64)
fn ssim(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let pixel = id.x;
    var contribution = vec4<f32>(0.0);
    if pixel < params.count {
        let row = pixel * 7u;
        let output = 8u * pixel;
        let rgb = vec3<f32>(gradients[output], gradients[output + 1u], gradients[output + 2u]);
        let gradient = rgb / f32(params.count)
            + vec3<f32>(value(row + 3u), value(row + 4u), value(row + 5u));
        let map = value(row + 1u);
        let full = value(row + 6u);
        let mean = value(row);
        let valid = source[row + 2u] <= 1u && finite(mean) && finite(map) && finite(full)
            && finite_rgb(gradient);
        contribution = vec4<f32>(mean, 0.0, 0.0, select(1.0, 0.0, valid));
        gradients[output] = gradient.x;
        gradients[output + 1u] = gradient.y;
        gradients[output + 2u] = gradient.z;
        let score_word = params.summary_words + ssim_summary_base() + pixel;
        if params.score_mode == 1u {
            let score = gradients[output + 5u] + select(0.0, full, (params.flags & 2u) != 0u);
            if !finite(score) { contribution.w = 1.0; }
            if stores_score_map() { summary[score_word] = bitcast<u32>(score); }
            gradients[output + 5u] = score;
        } else if params.score_mode == 2u {
            if stores_score_map() { summary[score_word] = source[row + 1u]; }
            gradients[output + 5u] = map;
        }
    }
    reduce(lane, group.x, ssim_summary_base(), contribution);
}

fn metric_row(offset: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(
        summary[offset], summary[offset + 1u], summary[offset + 2u], summary[offset + 3u]));
}

@compute @workgroup_size(64)
fn compact_metrics(@builtin(local_invocation_index) lane: u32) {
    let batch = (params.flags & 4u) != 0u;
    var rgb = vec4<f32>(0.0);
    var ssim = vec4<f32>(0.0);
    for (var offset = 4u * lane; offset < params.summary_words; offset += 256u) {
        rgb += metric_row(offset);
        if batch { ssim += metric_row(params.summary_words + offset); }
    }
    sums[lane] = rgb;
    ssim_sums[lane] = ssim;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride {
            sums[lane] += sums[lane + stride];
            ssim_sums[lane] += ssim_sums[lane + stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let rgb_words = bitcast<vec4<u32>>(sums[0]);
        let ssim_words = bitcast<vec4<u32>>(ssim_sums[0]);
        for (var word = 0u; word < 4u; word++) {
            summary[word] = rgb_words[word];
            if batch { summary[4u + word] = ssim_words[word]; }
        }
    }
}
