# P3-E2-S8 按透明度选择（#149）

`pensieve_gpu::opacity_select` owns the raw-logit to user-visible opacity
contract. `pensieve_editor::SelectionSet::apply_opacity_select` binds it to a
locked instance and publishes the query result through the existing bitmap
operations.

## Numeric contract

A stored opacity value is a raw `f32` logit. The user-visible value is
`sigmoid(logit)` with the stable piecewise implementation below.

```text
x >= 0: 1 / (1 + exp(-x))
x <  0: e / (1 + e), where e = exp(x)
```

The CPU reference and WGSL use the same branches. The negative branch
flushes subnormal exponentials to zero. The scalar reference evaluates the
quotient of the f32 exponential in f64 and rounds once to f32. Rounding the
denominator to f32 first can reverse adjacent results near `-ln(2)`.
Both signed zero logits map to 0.5. NaN and negative infinity map to 0, so
visible rows with these values can match a query containing zero. Positive
infinity maps to 1. The shader classifies raw bits before floating-point math.

## Endpoint ownership

Both endpoints must be finite, lie in `[0, 1]` and satisfy `min <= max`.
This check precedes expansion and any GPU allocation or queue write. A
single opacity target uses `min == max`. Signed zero endpoints compare as
positive zero. Replay retains the original bits, including signed zero.

The interval is closed **after** four outward representable f32 steps
(4 ULPs) on each side, clipped to [0, 1]. With nonnegative f32 bit patterns
as unsigned integers, the exact membership rule is

```text
lo = max(0, bits(abs(min)) - 4)
hi = min(bits(1.0), bits(abs(max)) + 4)
hit = lo <= bits(opacity) <= hi
```

This differs from a strict closed interval on the original endpoints.
For a singleton query at 0.5 the fourth neighbor in either direction is
included, the fifth is excluded. Integer comparisons preserve subnormal
thresholds on Metal even if native floating-point math flushes them to zero.

Native shader `exp` can disagree with scalar `exp` at an expanded boundary.
The host finds the first ordered logit key reaching each cutoff by binary
search over f32 encodings (at most 64 scalar probes per query, independent
of the input). For the upper cutoff it uses the next float above the
inclusive bound. WGSL computes the sigmoid and uses the half-open key
range for results within 256 float steps of a cutoff or the subnormal
transition. This guard determines which comparison runs and adds no
tolerance to the four steps. It covers the observed Metal approximation
error. The contract concerns hit bits, not bitwise equality of intermediate
exponentials. No per-row CPU selection or readback correction is needed
on the GPU path.

## Visibility and snapshots

The query domain is the conjunction of the source `Mask::Visibility` bit and
`EvaluatedScene::is_visible`. Cropped, hidden, logically deleted, and original
hidden rows therefore cannot produce hits. An attached evaluated scene must
match the locked source snapshot. Selection-only sessions also recheck that the
GPU asset store still contains the same host point table, rejecting released or
replaced assets before allocation.

## Results and resource limits

The GPU and independent CPU paths return row-order bitmap words and a replay
record containing exact query bits, row count, and words. The output tail is
masked to live rows, including non-32 row counts. The GPU path uses `u32` row
and parameter fields and checks `max_storage_buffer_binding_size` and
`max_compute_workgroups_per_dimension` before allocation or dispatch. A limit
failure returns `OpacitySelectError::StorageLimit` before any GPU creation
and leaves the published IDs, frame and bitmap unchanged.

Publishing uses the existing `Replace`, `Union`, `Subtract`, `Intersect`, and
`Clear` semantics. Empty hits preserve the prior set for `Union` and
`Subtract`, and clear it for `Replace`, `Intersect`, and `Clear`.
