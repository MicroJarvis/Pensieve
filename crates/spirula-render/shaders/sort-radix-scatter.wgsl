// spirula-shader: sort-radix-scatter version: 1
struct Params { count: u32, sources: u32, shift: u32, tiles: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

const PREFIX_BLOCK_SIZE: u32 = 1024u;
var<workgroup> ranks: array<u32, 16 * 16>;
var<workgroup> wide_digits: array<u32, 64>;

fn bit_match(mask: u32, bucket: u32, bit: u32) -> u32 {
    let bit_set = (bucket & bit) != 0u;
    let ballot = subgroupBallot(bit_set).x;
    return mask & select(~ballot, ballot, bit_set);
}

@compute @workgroup_size(64)
fn scatter(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_size) width: u32,
) {
    let block = group.y * grid.x + group.x;
    let thread = subgroup * width + lane;
    let index = block * 64u + thread;
    let valid = index < p.count;
    let offset = 8u + 4u * index;
    var bucket = 0u;
    var key: vec4<u32>;
    if valid {
        key = vec4<u32>(src[offset], src[offset + 1u], src[offset + 2u], src[offset + 3u]);
        let digit_word = select(key.y, key.x, p.shift >= 32u);
        bucket = (digit_word >> (p.shift & 31u)) & 15u;
    }
    let previous = (1u << (lane & 31u)) - 1u;
    var mask = subgroupBallot(valid).x;
    mask = bit_match(mask, bucket, 1u);
    mask = bit_match(mask, bucket, 2u);
    mask = bit_match(mask, bucket, 4u);
    mask = bit_match(mask, bucket, 8u);
    let rank = countOneBits(mask & previous);
    if width > 32u {
        wide_digits[thread] = bucket;
    } else if valid && rank == 0u {
        ranks[subgroup * 16u + bucket] = countOneBits(mask);
    }
    workgroupBarrier();
    if valid {
        let groups = (p.count - 1u) / 64u + 1u;
        let entry = bucket * groups + block;
        let scratch = 8u + 4u * p.count;
        var position = 0u;
        if width > 32u {
            for (var prior = 0u; prior < thread; prior++) {
                position += u32(wide_digits[prior] == bucket);
            }
        } else {
            position = rank;
            for (var prior = 0u; prior < subgroup; prior++) {
                position += ranks[prior * 16u + bucket];
            }
        }
        if entry % PREFIX_BLOCK_SIZE != 0u {
            position += src[scratch + entry - 1u];
        }
        if 16u * groups > PREFIX_BLOCK_SIZE {
            position += dst[scratch + entry / PREFIX_BLOCK_SIZE];
        }
        let output_offset = 8u + 4u * position;
        dst[output_offset] = key.x;
        dst[output_offset + 1u] = key.y;
        dst[output_offset + 2u] = key.z;
        dst[output_offset + 3u] = key.w;
    }
}
