# Spatial outlier selection

`pensieve_editor::selection::SelectionSet::apply_outlier_select` evaluates a
replayable spatial query against one locked instance and publishes the result
through the existing GPU `SelectionSet` bitmap.

## Query contract

`OutlierQuery` contains a finite, strictly positive `radius` and a finite,
non-negative integer `min_neighbors` representable as a `u32`. A point is
selected when fewer than `min_neighbors` other visible points lie within
Euclidean distance `<= radius`. The point itself is excluded by row identity. Different
stable IDs at the same coordinate are counted independently. A zero-neighbor
point is selected whenever `min_neighbors` is greater than zero.

The coordinate source is the attached `EvaluatedScene` parameters when one is
present. The source asset parameters are used when no evaluation is attached.
The query domain is the conjunction of the source `Mask::Visibility` bit and
the evaluated scene visibility. Hidden, logically deleted, and cropped rows
therefore cannot be hits or neighbors. Non-finite coordinates are omitted from
the spatial index and receive no hit.

The spatial hash checks the current cell and its 26 neighbors. Cell width
is the next `f64` above the promoted radius so points across zero remain
candidates when their `f64` separation rounds to the radius. The inclusive
test `distance_squared <= radius_squared` uses the original radius and
`f64` arithmetic. Cell coordinates saturate at
the `i64` limits so legal extreme floating-point inputs do not overflow an
integer conversion.

For a scheduler created with `EditScheduler::published`, the GPU asset
store must still contain the very same host point table when the query
starts. Release and re-publication invalidate the old source even if all
numeric versions match. An owned training table has no such dependency.

## Results and replay

`OutlierSelection::words()` contains row-order operand bits and
`OutlierSelection::stats()` contains stable-ID neighborhood counts for visible
finite-coordinate rows. `OutlierSelection::replay()` stores the exact radius
and threshold bit patterns, row count, and operand words. Applying the query
uses the same `Replace`, `Union`, `Subtract`, `Intersect`, and `Clear` bitmap
semantics as other editor selections. Validation completes before GPU work, so
an invalid query leaves the previous bitmap and statistics unchanged.
