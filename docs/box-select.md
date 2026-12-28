# World box selection (#147)

In Studio choose **Select → Box**. Edit the two world-space corners,
choose a set operation and press **Apply box**. Each control stays attached
to its own endpoint as you drag across the other. Numeric text commits on
Enter or loss of focus. Invalid text, including overflow to infinity in
f32, leaves the last valid value intact.

**Wireframe** adds twelve world edges to the existing crop guide pass.
Near and far clipping, lens distortion and projection affect the guide
only. A flat, linear or point query draws no edges. Turning the guide off,
Cancel, Escape, secondary click, switching tools, locking and suspending
all remove it. A superseded guide cannot supply a selectable frame.

## Closed boundaries

Both corners are arrays of three finite f32 values. Reject any nonfinite
component before taking extrema. Normalize signed zeros to positive zero
and store per-axis minima in corner_a and maxima in corner_b. All eight
endpoint permutations therefore have the same representation.

Apply modifiers in stack order, including each evaluated row's storage
rounding. Use the final packed center or the source center when unchanged.
As in [Sphere](sphere-select.md), promote the center and the instance's
stored f32 affine columns to f64 and transform the point in f64. This
represented world center defines membership, including any rounding in
that multiply and sum. A disposable preview may round differently.

A visible finite center matches when every coordinate lies between its two
bounds, inclusive. Faces, edges and vertices count. A collapsed interval
requires exact equality. There is no tolerance, camera test or occlusion
test. Both source and evaluated visibility must allow the row, and the
instance must be visible with nonzero opacity.

CPU selection compares f64 coordinates directly. For Metal, encode each
finite coordinate and bound independently as a pair of u32 words. Merge
signed zeros, invert all bits for negatives and flip just the sign bit for
nonnegatives. Lexicographic unsigned order now agrees with numeric order.
WGSL performs the six comparisons and writes the row bitmap atomically.
No GPU float contraction, subnormal flushing or conversion back to f32 can
change the result. The input has a 48-byte header and 28 bytes per row.

## Publication and replay

The Select lease, asset publication, frame, instance and evaluated source
are checked before computing hits. Hits are resolved to stable IDs within
the instance and staged with the bitmap before publication. Replace and
Intersect with an empty operand clear the selection. Add (Union), Subtract
and Toggle with an empty operand preserve it. Clear is a separate command.

A ClickAction::Box stores canonical corners, instance state and operation
inside the ClickRecord frame, viewport, camera and node envelope. Replay
checks the displayed snapshot and recomputes hits. Repeat a transaction
from the same prior set, especially for Toggle. A changed evaluation Arc
requires a new frame. Invalid queries and stale replay leave both the
selection and the previous record intact.
