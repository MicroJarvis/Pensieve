struct Edit {
    op: u32,
    tail: u32,
    operand: array<u32>,
}
@group(0) @binding(0) var<storage,read> edit: Edit;
@group(0) @binding(1) var<storage,read_write> words: array<u32>;
@group(0) @binding(2) var<storage,read_write> count: atomic<u32>;

@compute @workgroup_size(64)
fn combine(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let n = arrayLength(&words);
    if i >= n { return; }
    let a = words[i];
    let b = edit.operand[i];
    var result = 0u;
    switch edit.op {
        case 0u: { result = b; }
        case 1u: { result = a | b; }
        case 2u: { result = a & b; }
        case 3u: { result = a & ~b; }
        case 5u: { result = a ^ b; }
        default: {} // Clear
    }
    if i == n - 1u { result &= edit.tail; }
    words[i] = result;
    atomicAdd(&count, countOneBits(result));
}
