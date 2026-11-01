# Render-owned training resource query (P5-F02 / S01.3 prerequisite)

`spirula-render::TrainingRenderBounds::for_shape(width, height, sources, options)`
provides allocation-free bounds for the existing SH0 / pinhole / Save training
forward and combined GPU backward. It creates neither a scene nor a device.
This supplies byte-layout facts to [schema-3 step admission](owner-memory-admission.md).
It does not cover all training owners or reference strategy variants.

## Counts and ownership

The pair bound is `min(sources * tile_count, effective_pair_caps)` using the
existing nested composite/tile/sort cap rules. Sixty-five coincident splats
in a 1×1 image emit 65 real pairs and are not limited to 64 per pixel.
The work bound is pair count times tile area. It may exceed a caller's
backward visit allowance; report and reject that mismatch explicitly rather
than treating the work allowance as a geometry or contribution bound.

Returned fields separate forward host peak, retained forward state, forward
GPU peak, backward host/GPU peaks and the largest individual buffer. These
are logical owned payload / accounted buffer-and-staging bytes; they exclude
caller model/scene/loss gradients, allocator/driver overhead, stack and RSS.
Train owns the simultaneous caller lifetimes and loader budgets. Aggregate
GPU demand must not be compared to a per-buffer adapter limit.

Bounds apply to successful calls within the declared pair caps. A scene whose
actual intersections exceed the cap still fails the projection owner's
pre-emission check; the query does not promise that every geometry will fit.
It reports byte demand without comparing the caller's byte budgets. Invalid
source counts/dimensions, tile/pair extents and Recompute state policy fail.

## Shared execution helpers

- Tile execution and the query share projection/scan and emission GPU peaks.
- Sort execution and the query share checked buffer/input/readback sizes and
  both GPU stage peaks.
- Composite and saved-forward use the existing host-stage, GPU pack/output,
  mapping and retained-state bound helpers.
- Raster VJP execution and the query share its input/output, retained-gradient,
  host and GPU byte calculations. Combined backward adds retained raster state
  to the parameter-stage host bound and takes the maximum GPU stage peak.
- Parameter VJP uses its existing byte-bound helper, including WGSL host copies.

The refactor preserves dispatch, output, thresholds, resource release and
failure semantics. No shader or algorithm is changed. The public query exposes
portable integers only, and `wgpu` stays inside `spirula-gpu`.

## Evidence and remaining gates

`training_resource_bounds` independently constructs CPU tile bins and runs real
GPU forward/backward for 65 coincident sources at 1×1, 17×9 and 160×120.
Actual pair counts, retained host capacities and owner metrics must fit the
query, and context allocation accounting returns to zero. Tests distinguish
the maximum individual buffer from stage totals and check pair caps and invalid
shapes. Existing render numerical, failure, timeout, cancellation and pressure
regressions remain part of full required-GPU verification.

S01.3 remains open. New schema-3 step admission uses this query; the old
64-candidate/56-byte formula remains only to preserve historical signed plans.
The query does not implement reference initialization/preallocation, growth,
snapshot or all-training host ownership, and it is not PSNR/time evidence.

2026-11-02, macOS / Apple M5 Max / Metal: focused required-GPU suite **3/3**
passed. GPU stage metrics versus the allocation-free bounds (bytes):

| Shape / sources | Actual / bounded pairs | Forward actual / bound | Backward actual / bound | Largest buffer bound |
|---|---|---|---|---|
| 1×1 / 65 | 65 / 65 | 25,304 / 25,304 | 29,312 / 29,312 | 8,448 |
| 17×9 / 65 | 390 / 390 | 46,864 / 46,864 | 43,360 / 43,360 | 15,408 |
| 160×120 / 65 | 3,640 / 19,500 | 1,362,624 / 1,870,144 | 1,371,072 / 1,878,592 | 933,024 |

Independent context peak counters fit the larger stage bound and current
accounting returned to zero after each execution. The last scene demonstrates
that source×tile is conservative rather than an assertion that all splats
cover every tile.

With `SPIRULA_REFERENCE_REPO` pointing to the clean pinned reference and
`SPIRULA_REQUIRE_RENDER_GPU=1`, `cargo run -p spirula-xtask -- verify`:
**8/8 passed, 115.1 seconds**, including fixtures/docs/policy/reference,
fmt/check, workspace tests, clippy and diff. No PSNR/time gate is closed.
