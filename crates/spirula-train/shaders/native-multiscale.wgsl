// spirula-shader: native-multiscale version: 1
// Three-buffer ABI with 64-byte Params. Matches multi_scale_loss.slang
// ms_downsample_f / ms_downsample_masked_f / ms_downsample_b /
// ms_upsample_f / ms_zero_masked_grad (batch=1, fp32).
struct Params {
  sw: u32,
  sh: u32,
  dw: u32,
  dh: u32,
  channels: u32,
  scale_pow2: u32,
  a_bits: u32,
  b_bits: u32,
  count: u32,
  unused0: u32,
  unused1: u32,
  unused2: u32,
  unused3: u32,
  unused4: u32,
  unused5: u32,
  unused6: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn rf(i: u32) -> f32 { return bitcast<f32>(src[i]); }
fn wf(i: u32, v: f32) { dst[i] = bitcast<u32>(v); }
fn child(c: u32, dim: u32) -> vec2<u32> {
  let a = min(2u * c, dim - 1u);
  let b = min(2u * c + 1u, dim - 1u);
  return vec2<u32>(a, b);
}

@compute @workgroup_size(64)
fn downsample_box(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if i >= p.count { return; }
  let y = i / p.dw;
  let x = i - y * p.dw;
  let ys = child(y, p.sh);
  let xs = child(x, p.sw);
  for (var c = 0u; c < p.channels; c++) {
    var acc = 0.0;
    let idxs = array<u32, 4>(
      (ys.x * p.sw + xs.x) * p.channels + c,
      (ys.x * p.sw + xs.y) * p.channels + c,
      (ys.y * p.sw + xs.x) * p.channels + c,
      (ys.y * p.sw + xs.y) * p.channels + c,
    );
    for (var k = 0u; k < 4u; k++) { acc += rf(idxs[k]); }
    wf(i * p.channels + c, acc * 0.25);
  }
}

@compute @workgroup_size(64)
fn downsample_masked(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if i >= p.count { return; }
  let y = i / p.dw;
  let x = i - y * p.dw;
  let ys = child(y, p.sh);
  let xs = child(x, p.sw);
  let pix = array<u32, 4>(
    ys.x * p.sw + xs.x,
    ys.x * p.sw + xs.y,
    ys.y * p.sw + xs.x,
    ys.y * p.sw + xs.y,
  );
  let n_src = p.sw * p.sh;
  var n = 0;
  var acc = vec3<f32>(0.0);
  var boxv = vec3<f32>(0.0);
  for (var k = 0u; k < 4u; k++) {
    let pi = pix[k];
    let base = pi * p.channels;
    let v = vec3<f32>(rf(base), rf(base + 1u), rf(base + 2u));
    boxv += v * 0.25;
    // Mask plane packed after RGB: n_src*channels + pixel.
    if src[n_src * p.channels + pi] != 0u {
      acc += v;
      n += 1;
    }
  }
  let outb = i * p.channels;
  if n != 0 {
    let inv = 1.0 / f32(n);
    wf(outb, acc.x * inv);
    wf(outb + 1u, acc.y * inv);
    wf(outb + 2u, acc.z * inv);
  } else {
    wf(outb, boxv.x);
    wf(outb + 1u, boxv.y);
    wf(outb + 2u, boxv.z);
  }
}

@compute @workgroup_size(64)
fn downsample_mask(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if i >= p.count { return; }
  let y = i / p.dw;
  let x = i - y * p.dw;
  let ys = child(y, p.sh);
  let xs = child(x, p.sw);
  var v = 0u;
  let idxs = array<u32, 4>(
    ys.x * p.sw + xs.x,
    ys.x * p.sw + xs.y,
    ys.y * p.sw + xs.x,
    ys.y * p.sw + xs.y,
  );
  for (var k = 0u; k < 4u; k++) {
    if src[idxs[k]] != 0u { v += 1u; }
  }
  dst[i] = select(0u, 1u, v >= 2u);
}

@compute @workgroup_size(64)
fn upsample(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if i >= p.count { return; }
  let y = i / p.sw;
  let x = i - y * p.sw;
  let a = bitcast<f32>(p.a_bits);
  let b = bitcast<f32>(p.b_bits);
  let yl = y / p.scale_pow2;
  let xl = x / p.scale_pow2;
  for (var c = 0u; c < p.channels; c++) {
    let hi = i * p.channels + c;
    // dst holds the fine buffer (pre-uploaded); src holds coarse.
    var v = select(0.0, a * bitcast<f32>(dst[hi]), a != 0.0);
    if yl < p.dh && xl < p.dw {
      let li = (yl * p.dw + xl) * p.channels + c;
      v += b * rf(li);
    }
    wf(hi, v);
  }
}

@compute @workgroup_size(64)
fn zero_masked(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if i >= p.count { return; }
  // src = mask plane; dst = packed RGB grads (3 f32 per pixel).
  if src[i] != 0u { return; }
  let o = i * 3u;
  wf(o, 0.0);
  wf(o + 1u, 0.0);
  wf(o + 2u, 0.0);
}
