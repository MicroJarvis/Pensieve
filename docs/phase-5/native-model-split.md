# S13.2：long-axis model split rows

`ReferenceSplatModel::apply_long_axis_split_rows` stages the parameter half of pinned
`long_axis_split_3dgs`: choose the strict longest log-scale axis, shrink it by `log(0.5)`,
shrink the other axes by `log(0.85)`, rotate the mean delta by normalized WXYZ, update
both means/scales/opacities, and copy DC/SH appearance to the destination row.

The method validates active donors, destination capacity, uniqueness and opacity factor
before mutation. It is paired with the optimizer state migration seam, but generation
publication, quantized codecs, and growth rollback remain open. Focused model split test
passes; no default worker or full refinement path is switched.
