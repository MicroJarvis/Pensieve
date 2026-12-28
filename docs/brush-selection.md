# Continuous brush selection (#145)

In Studio, enable **Select**, choose **Brush**, and drag the **Radius** value
in logical screen points (default 8). A press paints a disk. Moving sweeps
that disk along the open path. Releasing commits once. Escape, secondary
press, focus loss, navigation, a changed preview, and changing controls
discard a held stroke. The ring and trace are clipped to the viewport and
drawn above Studio's native image.

`PixelViewport::brush` converts each absolute logical sample at the recorded
DPI before subtracting the rounded physical image origin. The radius scales
with DPI. The geometry is a union of closed capsules with no automatic link
from last to first. Projected centers retain subpixel precision. Only the
image domain is half-open. A nonintersecting footprint is invalid, whereas
an intersecting footprint with no eligible centers is a valid empty operand.

Brush uses the [existing picking modes](picking.md).

| Brush name | Studio mode | Rule per occupied pixel |
|---|---|---|
| VisibleFrontmost | Visible | Nearest eligible visible center |
| DepthFiltered | Dominant | Greatest surviving contribution after depth-ordered compositing |
| AllProjected | Through | Every covered center after clipping and visibility masks |

The first two reuse the rectangle GPU reducer. Centers outside the sweep
can attenuate candidates in the same cell. A packed eligibility mask keeps
those occluders out of the result. Every batch reads one 32-bit row index
per candidate cell, capped at 4096 cells and 1/16 of RGBA8 frame bytes.
Complete depth stacks stay together. Through skips winner readback. The
CPU projection scratch scales with source rows and the path, independently
of the swept bounding box. A stack that exceeds device limits fails the
entire edit.

`ClickAction::Brush` retains both the logical inputs and derived physical
geometry. Replay rechecks those against the displayed frame and edit lease.
The selection lock rejects replay and cancels held gestures. The editor
applies one complete operand using Replace, Add (Union), Subtract, Intersect,
or Toggle (symmetric difference). Clear stays a separate command.

On macOS run `RUST_TEST_THREADS=1 cargo test -p pensieve-ui --test brush_select_metal --offline --locked -- --nocapture`.
Add `--release` before the separator to verify the optimized build.
