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
  cargo test -p pensieve-editor --lib --offline --locked $profile -- --nocapture || exit 1
  cargo test -p pensieve-brush --lib --offline --locked $profile -- --exact display::modifiers::evaluated_viewport --nocapture || exit 1
done
```
