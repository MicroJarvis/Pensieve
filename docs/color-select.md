# P3-E2-S7 按颜色选择（#148）

`pensieve_gpu::color_select` owns the color query contract. `pensieve_editor::SelectionSet::apply_color_select` binds that query to a locked edit frame and publishes the result with the existing selection bitmap operations.

## Color and distance contract

`ColorSpace::LinearRgb` compares the Brush SH result after the `+0.5` offset and final clamp to `[0, 1]`. `ColorSpace::Srgb` applies the standard sRGB forward transfer function to that clamped linear value before comparison. The target color is expressed in the selected space.

The only distance metric is `ColorDistance::Euclidean`. Selection uses squared RGB distance and owns the boundary with

```text
distance² <= threshold² + tolerance
tolerance = 0                         when threshold == 0
tolerance = 4 * f32::EPSILON * max(1, threshold²) otherwise
```

Negative, NaN, and infinite thresholds are rejected. NaN and infinite target channels are rejected. The rejection happens before allocation or queue writes, so the GPU ledger and prior selection remain unchanged.

## SH evaluation and camera direction

The view direction is exactly `normalize(mean - camera_pos)`, matching Brush's `project_visible` kernel. Brush culls a zero-length direction before SH evaluation. Color selection uses a deterministic `+Z` fallback for a zero-length vector so the query remains defined for a Gaussian center equal to the camera.

`ShEvaluation::DcOnly` and `ShEvaluation::Degree0` evaluate coefficient zero with `SH_C0 = 0.2820948`. Degrees 1, 2, and 3 add the standard Brush Sloan basis terms for the first 4, 9, and 16 coefficients. The result adds `0.5`, replaces non-finite intermediate values with zero, clamps to `[-100, 100]`, then clamps the selected-space linear value to `[0, 1]` before optional sRGB encoding.

## Visibility and snapshots

The editor path requires the current `LockedInstance`. It rejects a stale selection frame and rechecks `EvaluatedScene::matches_source` before dispatch. A row must pass the source `Mask::Visibility` bit and `EvaluatedScene::is_visible`. Rows hidden by evaluated modifiers, deleted from the current point table, cropped out, or absent from the current snapshot never enter the color query.

The low-level GPU path returns a bitmap and a `ReplayRecord` containing the query bit patterns, selected mode, row count, and output words. Replaying the same parameters and view produces the same words. `SelectionSet` publishes through `Replace`, `Union`, `Subtract`, `Intersect`, and `Clear` using the existing #141 bitmap semantics. Replace and Intersect clear on an empty hit set. Union and Subtract preserve the prior set. The final bitmap tail word is masked to live rows.

The no-window Metal integration binary is `crates/pensieve-gpu/tests/color_select_metal.rs`. It compares GPU and CPU words across both color spaces, DC and SH degrees 0 through 3, repeats replay, exercises 4,097 rows and tail masking, checks invalid-query zero-write behavior, and covers all five bitmap operations.
