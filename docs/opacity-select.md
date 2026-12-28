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

The CPU reference and WGSL use the same branches. NaN logits are defined as
opacity `0.0`. `-Inf` maps to `0.0` and `+Inf` maps to `1.0`. These explicit
branches avoid overflow and make the behavior well-defined under Apple Metal
fast-math. Values beyond the useful exponential range naturally converge to
zero or one, including `-1000`, `-88.7`, `+88.7`, `+1000`, and `f32::MAX`.

`OpacitySelectQuery { min, max }` is a closed interval. A point is selected
when `opacity >= min && opacity <= max`, including exact `0.0`, `0.5`, and
`1.0` endpoints and zero-width intervals. The implementation expands each
endpoint by four representable `f32` ULPs to absorb the documented Metal
fast-math exponential rounding. This remains a narrow band and is part of the
CPU/GPU boundary contract. Both endpoints must be finite, lie in
`[0, 1]`, and satisfy `min <= max`. Invalid bounds are rejected before GPU
allocation or queue writes.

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
failure leaves the previous `SelectionSet` bitmap unchanged.

Publishing uses the existing `Replace`, `Union`, `Subtract`, `Intersect`, and
`Clear` semantics. Empty hits preserve the prior set for `Union` and
`Subtract`, and clear it for `Replace`, `Intersect`, and `Clear`.
