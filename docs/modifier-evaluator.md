# P3-E3-S1 Modifier evaluator

`pensieve-editor::ModifierEvaluator` consumes one immutable `PointSnapshot`
from `AssetPoints` and produces an independent `pensieve_scene::EvaluatedScene`.
The source asset, source `PointVersion`, snapshot version, stable IDs and stack
version remain attached to every result. Source parameters are cloned into a
staged buffer, so stack edits and evaluation cannot mutate the asset history or
its original bytes.

The stack supports typed, serde-compatible translation and positive per-axis
scale modifiers. A node can target all rows, a stable ID set, or the selection
or visibility mask captured by the source snapshot. Add, remove, clear, enable,
scope, parameter and reorder operations validate before publishing their new
state. Cache entries are kept per node. Editing node `k` drops `k` and its
downstream entries while retaining reusable upstream results. A source version
mismatch drops old cache entries and returns `SourceChanged` until the caller
explicitly refreshes the source.

`pensieve_viewport::ModelRequest::with_evaluated` carries the result through
the viewport request. Brush writes the evaluated transform, SH and opacity
bytes into the resident model buffers before encoding the frame and recomputes
camera bounds and depth order from the evaluated positions. Every unmodified
request writes the immutable host snapshot back first, so disabling or clearing
an override restores the resident asset path exactly.

Permanent unit coverage lives in `crates/pensieve-editor/src/lib.rs`. It checks
translation and scale order against independent point references, local stable
ID scope, serialization, disabled and empty stacks, cache reuse, invalid IDs,
invalid reorder indices, and source version changes.
