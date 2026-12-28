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

## P3-E3-S3 Crop Volume

Use `Modifier::Crop(CropVolume::boxed(pose, half_extents, keep)?)` or
`CropVolume::sphere(pose, radius, keep)`. The scene crate owns the data and
evaluator. The editor re-exports the same types. A crop tests each in-scope
Gaussian **center** at its current stack position. It intersects the incoming
visibility mask with the result. Stable IDs, source masks, row count, and
parameter bytes survive unchanged. Subsequent visibility scopes use this
intersection. Selection and ID scopes retain their original identities.

The inverse in f64 subtracts translation, applies the conjugate of the
normalized XYZW quaternion, then divides by positive axis scales. A sphere
under nonuniform scale is an ellipsoid in asset space. Local half-extents
and radii are finite in [1e-6, 1e6]. Each length d has inclusive tolerance
1e-9 times max(1, d). The sphere compares squared distance with the square
of the expanded radius. `KeepOutside` negates the same inclusive test.
Invalid edits fail before changing the stack version or prefix cache.

Pass the same immutable result to `ModelRequest::with_evaluated` and
`LockedInstance::with_evaluated` for a given instance. Reuse the same Arc
when accepting delayed picks. Replacing the publication invalidates them,
even if a different stack reports the same generation. Hidden rows never
enter the projection or picking list. Their selection bits survive bypass.
Crop alone can reuse the resident parameters. Parameter overrides keep
using the transient preview model.

Call `with_crop_overlay(true)` on the viewport request to draw active
crop guides in their authored asset coordinates. They use the current
camera, stay visible when all rows are filtered, and are excluded from
picking. The wireframe uses twelve box edges or three 32-segment rings.
For a new frame, update the node with `set_modifier`, evaluate again,
and bind the new result. Guides are off by default.

Run the fixed-camera, shared-asset check on Metal in both profiles.

~~~sh
for profile in '' '--release'; do
  RUST_TEST_THREADS=1 cargo test -p pensieve-brush --offline --locked $profile --lib display::modifiers::crop::crop_volume_viewport -- --exact --nocapture || exit 1
done
~~~

## P3-E3-S5 Noise Removal

Create a node with `Modifier::noise_removal(radius, min_neighbors)?` and
change its parameters with `set_modifier`. The wire form is
`{"NoiseRemoval":{"radius":0.75,"min_neighbors":2.0}}`. The query uses
the same f32 input limits and inclusive f64 distance test as
[spatial outlier selection](outlier-select.md). Both operations use the
spatial index in `pensieve_scene::modifiers::outlier`. The editor retains
its public query, replay and selection paths.

Every visible, finite center entering the node participates, including
points outside the write scope. The modifier counts other stable IDs at
the current evaluated coordinates and hides in-scope rows below the
threshold. It completes all counts before applying the mask. A second
cleanup node sees the first one's output. Zero preserves incoming visibility.
Selection bits and packed parameters are unchanged. Disabling or removing
the node restores its input subject to the rest of the stack. Publish the
result to both the render request and the locked pick instance as for Crop.

The scene tests compare against all pairs. The dedicated macOS test checks
the same asset in two instances against independent shorter Metal uploads.

~~~sh
for profile in '' '--release'; do
  RUST_TEST_THREADS=1 cargo test -p pensieve-scene --lib --offline --locked $profile modifiers::tests::noise_removal:: -- --nocapture || exit 1
  RUST_TEST_THREADS=1 cargo test -p pensieve-ui --test noise_removal_metal --offline --locked $profile -- noise_removal_metal --exact --nocapture || exit 1
done
~~~

## P3-E3-S7 Opacity Adjustment

Create `Modifier::OpacityAdjustment(OpacityAdjustment::new(scale, offset)?)`.
The editor re-exports the scene types. The wire form is
`{"OpacityAdjustment":{"scale":0.5,"offset":0.125}}`. Both fields are
required. Construction, deserialization, addition and replacement require
finite f32 values, scale in [0, 8] and offset in [-1, 1]. Scale zero
produces a constant. Only scale exactly 1 and offset exactly +0 or -0
bypass the conversion, sharing the incoming parameters bit for bit, even
for signed zero and extreme logits.

For each scoped row, read the **preceding** node's raw f32 opacity logit x.
A non-identity edit rejects a nonfinite scoped input without publishing a
partial result. Evaluate in f64 in the user-visible opacity space of
[opacity selection](opacity-select.md). Selection's f32 membership tolerance
does not apply to the arithmetic.

~~~text
t = exp(-abs(x))
a = (x < 0 ? t : 1) / (1 + t)
e = 2^-24
p = clamp(scale * a + offset, e, 1 - e)
stored = f32(ln(p) - log1p(-p))
~~~

The guard is the gap from 1 to its preceding f32 value. Both ends have
finite inverse logits even when the sigmoid rounds to 0 or 1. Replay
each node separately, including its clamp and f32 rounding. For instance,
doubling then halving an opacity of 0.75 gives about 0.5. Reversing the
order gives about 0.75. Epsilon is a storage guard only. Brush separately
discards contributions below 1/255 and caps per-pixel alpha at 0.999.

Use one evaluator per instance. After `SelectionSet::apply_opacity_select`,
assign `selection.modifier_scope(&locked)?` to the node to freeze the
instance's selected stable IDs. Later selections leave that scope intact.
All, IDs and Selection target their rows even if hidden. Visibility targets
the incoming visible subset. No opacity edit changes visibility, transforms,
SH, IDs or source masks. A hidden row therefore stays hidden.

On each edit call `set_modifier`, evaluate, then bind the same result Arc to
`LockedInstance::with_evaluated` and `ModelRequest::with_evaluated`. Brush
uploads a transient model for active edits. The headless Metal test compares
the numbered viewport attachments and RGB exports with an independent
back-to-front blend and checks resident GPU bytes after every render.

~~~sh
for profile in '' '--release'; do
  RUST_TEST_THREADS=1 cargo test -p pensieve-scene --lib --offline --locked $profile modifiers::tests::opacity:: -- --nocapture || exit 1
  RUST_TEST_THREADS=1 cargo test -p pensieve-ui --test opacity_adjustment_metal --offline --locked $profile -- --nocapture || exit 1
done
~~~

## P3-E3-S8 Bake and delivery

Call `ModifierEvaluator::sort_default()` explicitly to apply architecture §6.1.
The stages are Transform (including Translate and Scale), Crop Volume, Visibility
Mask (Hide and LogicalDelete), Noise Removal, Color Correction and Opacity
Adjustment. Equal stages retain their incoming order. Evaluation preserves
subsequent user reordering.

For a published edit, bind the viewport result to the same `LockedInstance`
with `with_evaluated` and call `pensieve_editor::delivery::deliver_locked`.
The host-only entry is `delivery::deliver`. Both check the exact source and
evaluator revision. Callers choose a new destination directory under an
existing parent and a format. The caller allocates a fresh ID for
`Format::Bake { asset }`. An empty final visibility mask is rejected.

The directory contains `provenance.json` and one of the following files.

* `gaussians.f32` holds the three packed little-endian FP32 arrays in transform,
  SH and opacity-logit order. The row count is the length of the source ID list.
* `model.ply` follows #135 with default scene units and normalized rotations.
* `model.sog` follows #136 v2 or v3. The encoder sorts codebook values and
  emits points in input order.

In schema 1, `source` gives the original asset, topology and data generations.
`source_stable_ids[baked_row]` is the source stable ID for a zero-based stored
row. The ordered nodes and global enable flag are hashed as a JSON pair with
SHA-256. The lineage digest binds the row list, source, format, SH count and
stack revision to the stack and payload hashes. These checks detect accidental
changes. Keep the entire directory for #162. The separate manifest avoids the
64 KiB PLY header limit. Publication uses one no-replace directory rename
after both files are synced. The parent must support that operation.

`delivery::reopen(directory, id)` checks the manifest and reads a fresh
`AssetPoints` with default masks. Supply the recorded ID for a bake or a new
local ID for an export. Upload the returned parameters unchanged and render
with an empty stack. The saved nodes describe provenance and are never replayed.
These artifacts do not carry optimizer or training history.

The host regression is `pensieve-ui --test bake_deliver`. The standalone
macOS `bake_deliver_metal` test compares every channel of the 256 × 192
viewport with the original evaluated frame. Bake and PLY require an exact
match. The additional SOG fixture gate is one 8-bit level per channel.
The #136 parameter and appearance limits remain in [sog.md](sog.md).
