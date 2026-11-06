# Pinned render-floor batch observer

Offline macOS clang/libc++ capture, pin `9a24f09927944a795e7ba1bd8243a625bf419479`.
The observer includes the complete, unmodified archived `TrainerCore.cpp` to call
its private production `estimate_views_per_point`. The setup's batch-policy
statements are included as a byte-exact source slice, with only the diagnostic
`log` call suppressed. No backend/GUI runtime or old object is linked. This
observes the setup policy and estimator, not a complete TrainerSession run.

```sh
SPIRULA_REFERENCE_REPO=<clean-pinned-checkout> \
python3 tools/native-render-batch-golden/build.py \
  --root <fresh-external-root> --out <candidate-json>
```

The source checkout is also admitted by `spirula-xtask baseline --repo ... --json`
before and after capture. Ordinary checkouts and linked worktrees both work;
the shared source-only gate binds canonical root, local origin, pin/index and
raw tracked bytes, including status-hidden changes. The complete source record
stays external; portable fixture metadata excludes checkout/gitdir paths.
This may build the Rust development tool; it does not change the C++ runtime.

The root must be fresh and outside both repositories. All archived files are
compared to the pin before and after capture; source, slice, observer, compiler,
commands and binary identities are retained. Historical build failures remain
external evidence. This small observer does not close the full S00 provenance,
safe atomic publication or typed production-tensor gates.

Nine datasets / 108 policy combinations cover translated/reversed cameras,
zero/one/multiple seeds, quantile clamping, nearby frustum boundaries, cap
activation, caps below the base batch and batch above image count. Another
93 actual one-point estimator calls expose the visibility decisions, including
23 adjacent-f32 points around the pinhole cone. Compact alternating-visibility
recipes at 39,999/40,000/60,001 points test the production stride discontinuities;
the recipe is expanded before calling the real estimator.

Only train indices enter the estimate. The extra held-out camera tests split
isolation. Principal point offsets are deliberately noncentral: the reference
uses the focal-length/diagonal cone approximation and ignores principal point
and occlusion. The Rust consumer explicitly admits only non-warp pinhole data.
