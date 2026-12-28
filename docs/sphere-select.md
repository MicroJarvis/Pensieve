# World sphere selection (#146)

In Studio, choose **Select → Sphere**, enter world X, Y, Z and radius,
choose the set operation and press **Apply sphere**. Wireframe is opt-in.
It uses the crop overlay's clipping, distortion and line pass for three
orthogonal great circles and an eight-pixel center cross. A zero radius
shows only the cross. Unchecking the guide, cancelling (Cancel, Escape
or secondary click), locking, leaving the tool or suspending the viewport
discards the guide. Changing the guide invalidates pending guide frames.
There is no perspective, pixel, occlusion or camera clipping test for
selection itself.

## Coordinate and boundary contract

The source visibility bit and the evaluated visibility bit must both
allow a row. Hidden instances and instances with zero opacity contribute
no hits. Read XYZ from the final evaluated packed row, or the source row
when no override exists. The scene graph only gives transforms to
instances. Promote its stored f32 affine matrix and the row to f64 and
multiply the column vector in world space, including signed scale,
rotation and translation. This f64 result is the world center of the
Gaussian. Nonfinite positions cannot match. The preview uses disposable
f32 rows and transforms the covariance factor as well. Preview rounding
and the renderer's representable extent do not define membership.

The query contains three finite f32 world coordinates and a finite
nonnegative f32 radius. Normalize all signed zeros to positive zero.
A row belongs exactly when the squared Euclidean distance between these
represented positions is at most the squared radius. There is no epsilon.
A zero radius requires exact coincidence. Distances that round to the
radius in ordinary floating point can still be strictly outside.

The CPU reference sums exact products using fused residuals and TwoSum.
The compute path uploads world coordinates and the query as signed
magnitudes. It does no host distance comparison or result correction.
WGSL forms the signed polynomial sum of x² − 2xc + c² over the three
axes, subtracts r² and tests its sign and exact zero. Integer arithmetic
avoids Metal floating-point contraction and subnormal flushing.

Each world coordinate has magnitude below 2^258 and is a multiple of
2^-298 (products of finite f32 inputs). A 352-bit bias leaves room for
all 52 fraction bits. Each aligned significand fits in six base-2048
digits. A product needs an offset of at most 100 digits and ten further
digit indices. The 112 signed accumulators allow carry propagation and
each column before carry is bounded by 78 × 2047². The GPU input uses
48 header bytes and 40 bytes per row. Oversized bindings or dispatches
fail before allocation. Only the row bitmap is read back.

## Publication and replay

The editor checks the Select lease, published frame, source identity
and evaluated snapshot before dispatch. The toolbar records a
`ClickAction::Sphere` with canonical query, instance state and operation
inside the existing instance, frame, camera and viewport envelope.
Replay recomputes hits on the same displayed snapshot. A changed
evaluation Arc requires a new frame, even for equal stack counters.
The editor resolves stable IDs per node and stages the GPU bitmap
before publishing. Add uses Union. Empty Replace and Intersect clear,
while empty Add, Subtract and Toggle preserve the prior set. Toggle
is relative to the prior set, so reproducing a transaction requires the
same starting set. Clear remains a separate command.

The macOS integration test is `pensieve-ui/tests/sphere_select_metal.rs`.
It uses one registered device, real compute, real egui controls and
completed frame readback. Its direct f64 oracle covers representable
boundaries and adjacent samples. Separate analytic assertions cover
mixed exponents where ordinary f64 distance arithmetic loses the sign.
