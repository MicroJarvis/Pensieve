// Evaluate sum((x-c)^2) - r^2 exactly, in units of 2^-704.
// Six base-2048 digits hold each aligned significand. The largest
// coordinate is below 2^258, so 112 digits also hold the final carry.
// At most 13 * 6 * 2047^2 per column, safely within signed i32.
struct Scalar { low: u32, high: u32, offset_sign: u32 }
struct Point { xyz: array<Scalar, 3>, visible: u32 }
struct Input { sphere: array<Scalar, 4>, points: array<Point> }
@group(0) @binding(0) var<storage, read> data: Input;
@group(0) @binding(1) var<storage, read_write> hits: array<atomic<u32>>;
var<private> digits: array<i32, 112>;

fn unpack(x: Scalar) -> array<i32, 6> {
    let a = x.low;
    let b = x.high;
    return array<i32, 6>(i32(a & 2047u), i32((a >> 11u) & 2047u),
        i32(((a >> 22u) | (b << 10u)) & 2047u), i32((b >> 1u) & 2047u),
        i32((b >> 12u) & 2047u), i32(b >> 23u));
}

fn product(a: Scalar, b: Scalar, factor: i32) {
    let x = unpack(a);
    let y = unpack(b);
    let start = (a.offset_sign & 255u) + (b.offset_sign & 255u);
    let scale = select(factor, -factor, ((a.offset_sign ^ b.offset_sign) >> 31u) != 0u);
    for (var i = 0u; i < 6u; i++) {
        for (var j = 0u; j < 6u; j++) {
            digits[start + i + j] += scale * x[i] * y[j];
        }
    }
}

@compute @workgroup_size(64)
fn sphere(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    if row >= arrayLength(&data.points) || data.points[row].visible == 0u { return; }
    for (var i = 0u; i < 3u; i++) {
        let x = data.points[row].xyz[i];
        let c = data.sphere[i];
        product(x, x, 1);
        product(x, c, -2);
        product(c, c, 1);
    }
    product(data.sphere[3], data.sphere[3], -1);
    var carry = 0i;
    var remainder = 0i;
    for (var i = 0u; i < 112u; i++) {
        let value = digits[i] + carry;
        remainder |= value & 2047i;
        carry = value >> 11u;
    }
    if carry < 0 || (carry == 0 && remainder == 0) {
        atomicOr(&hits[row / 32u], 1u << (row % 32u));
    }
}
