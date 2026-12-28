// Two scalar words keep the row stride at 28 bytes (no vec2 padding).
struct Key { high: u32, low: u32 }
struct Point { xyz: array<Key, 3>, visible: u32 }
struct Input { lower: array<Key, 3>, upper: array<Key, 3>, points: array<Point> }
@group(0) @binding(0) var<storage, read> data: Input;
@group(0) @binding(1) var<storage, read_write> hits: array<atomic<u32>>;

fn less(a: Key, b: Key) -> bool {
    return a.high < b.high || (a.high == b.high && a.low < b.low);
}

@compute @workgroup_size(64)
fn select_box(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    if row >= arrayLength(&data.points) || data.points[row].visible == 0u { return; }
    for (var i = 0u; i < 3u; i++) {
        let x = data.points[row].xyz[i];
        if less(x, data.lower[i]) || less(data.upper[i], x) { return; }
    }
    atomicOr(&hits[row / 32u], 1u << (row % 32u));
}
