# P3-E3-S1 Modifier evaluator

Use `ModifierEvaluator::new(&points)` for a live stack. Each call to
`evaluate(&points)` follows a newer publication of the same asset, drops the
entire old cache and evaluates against the new immutable snapshot. Stack edits
have their own generation. For a locked edit, use `from_snapshot(snapshot)`.
That evaluator rejects advances until the caller creates a new lock. Both paths
reject a different asset, backwards generations and same-version inputs that
differ from the snapshot, including float bit patterns and stable point IDs.

Translation offsets the center. Positive per-axis scale multiplies the center
and adds the natural log of each factor to the corresponding log scale. Serde
nodes target all rows, a stable ID set, or a selection or visibility mask.
Validation occurs on insertion and edit. An active scope containing a retired
ID fails evaluation until corrected or disabled.

The cache holds a shared prefix of completed nodes. A change at index k drops
that suffix. Reordering starts invalidation at the smaller index. Newly computed
entries become reusable only after the whole suffix succeeds. Disabled steps
share their input. The global switch preserves individual settings. Empty and
fully disabled stacks refer directly to the original snapshot.

`ModelRequest::with_evaluated` carries an immutable result into Brush. The viewer
checks it against the published asset before encoding. Active previews allocate
separate GPU tensors and depth order per frame, charged through submission
completion. This costs additional memory and upload time. Bypassed and ordinary
requests draw from the unmodified resident model.

## Permanent checks

Run both profiles on macOS with Metal. The viewport test renders an unmounted
scene, applies translation, bypasses the stack, re-enables it and clears it.
It waits for each numbered frame and compares all four channels of the egui
attachment with zero tolerance. It also checks the original GPU tensors after
each frame. Set `PENSIEVE_MODIFIER_CAPTURE` to an existing output directory to
save 129 by 97 RGBA8 frames and packed native FP32 transform, SH and opacity
buffers. The test selects Metal directly.

```sh
for profile in '' '--release'; do
  cargo test -p pensieve-scene --lib --offline --locked $profile modifiers::tests:: -- --nocapture || exit 1
  cargo test -p pensieve-brush --lib --offline --locked $profile -- --exact display::modifiers::evaluated_viewport --nocapture || exit 1
done
```

## P3-E3-S2 Transform

Give each instance its own evaluator, even for shared assets. A node such as

~~~json
{"Transform":{"translation":[0.25,-0.5,1.25],"rotation_xyzw":[0.2,0.4,0.4,0.8],"scale":[2,0.5,1.5]}}
~~~

operates on the preceding node's output in asset space. With column vectors,
the pivot is the asset origin, the order is T R S and the center becomes
R diag(scale) p + translation. The legacy Translate and Scale nodes keep their
original storage semantics. Transform preserves every SH coefficient (including
SH0) and opacity logit bit for bit. Higher-order viewing lobes stay in the
original basis. Appearance rotation and baking are outside this preview.

Transform uses Hamilton XYZW like LocalTransform. Serde, add and set_modifier
require finite parameters, absolute translation up to 1e6 scene units, each
scale in [1e-6, 1e6] and squared quaternion norm within 1e-6 of unity. The
rotation matrix constructor checks RᵀR and det R against I and +1 with absolute
tolerance 1e-6, then converts to XYZW. Matrices with scale or shear have no
wire representation. A half turn with two negative diagonal entries is valid.

Packed WXYZ source quaternions can be non-unit. Evaluation normalizes finite
nonzero inputs in f64. Log radii must encode finite positive normal FP32
radii before and after storage. Invalid rows, overflow or failure to converge
abort the candidate. For uniform scaling keep the source axis order, rotate
and add log(scale). Otherwise let Q be the input frame and r the exponential
of the stored log radii. Orthogonalize the columns of F = diag(scale) Q diag(r)
by one-sided Jacobi SVD in f64. Right plane rotations preserve F Fᵀ. Column
lengths give the new radii, normalized columns rotated by R give the axes of
R F Fᵀ Rᵀ. Descending lengths, fixed sweep order, stable ties, a final handedness
correction and nonnegative quaternion W give reproducible output. At repeated
or nearly repeated eigenvalues individual directions may vary within the
cluster. Compare the full covariance and radii there.

### Viewport interaction

Use pensieve_viewport::gizmo::Handle::geometry for the selected tool's segment
or ring. Pass pointer-down and motion through Frustum::ray in the asset frame.
Drag::begin binds a Transform node by ID. Drag::update returns an EvaluatedScene
for ModelRequest::with_evaluated. Drop the drag on release. Translation uses
closest approach along asset axes, rotation uses the signed angle in the ring
plane around the translated pivot, and scale uses the signed ratio along a
rotated local axis or the local XY diagonal. Updates use the initial pointer
and node values. Ambiguous rays, invalid edits and failed evaluations leave the
last accepted stack intact. The host supplies handle selection and drawing.
The tests run without a window or overlays.

~~~sh
for profile in '' '--release'; do
  cargo test -p pensieve-scene --lib --offline --locked $profile modifiers::tests::transform:: -- --nocapture || exit 1
  cargo test -p pensieve-viewport --lib --offline --locked $profile gizmo::tests:: -- --nocapture || exit 1
  cargo test -p pensieve-brush --lib --offline --locked $profile -- --exact display::modifiers::transform::gizmo_metal --nocapture || exit 1
done
~~~

The editor oracle expands Hamilton products, applies a literal affine matrix
and solves the symmetric characteristic cubic independently. Axis errors use
the sine of the angle, independent of sign. The Metal capture variable above
also saves source bytes and 24 pairs of .bin and .rgba files for the edited
instance, a shared-source control and a distinct-asset control. Compare each
frame with that instance's unmounted frame. Every pixel and all four channels
must match on bypass, clear and both controls. Each drag must change the
nonempty edited frame, and re-enabling must reproduce the last active frame.
