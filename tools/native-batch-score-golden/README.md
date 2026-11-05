# Offline raw split-batch score observations

The fixed reference is `9a24f09927944a795e7ba1bd8243a625bf419479`.
This tool is an offline oracle; Rust never invokes C++ or Python at runtime.

```sh
SPIRULA_REFERENCE_REPO=<pinned-checkout> MOLTENVK_DIR=<static-moltenvk-root> \
python3 tools/native-batch-score-golden/build.py \
  --root <fresh-external-directory> --compile-build <verified-archived-build> \
  --out fixtures/train-optim/native-batch-score.json
```

The helper archives the pinned sources and compares all source files with the
archived build before reusing its objects/backend. It recompiles the exact
`EngineTrainStep.cpp` with only its optimizer call symbol redirected to a wrapper.
The wrapper reads `fwd.accum_weight`, gradients and radii, then forwards the
original optimizer. The 24 cases cover each mode at B1 camera offsets 0/1/2/40,
B2/B3, heterogeneous B2 (operator-only), and a culled second view. The output
captures planar f32 `accum_weight` before optimizer, along with complete input
views, model, post-update parameters, optimizer moments, counters, and runtime
SPIR-V/Metal shader provenance. It deliberately disables map normalization,
clipping and power transforms so the capture proves raw Max/Sum/Avg fold only.
The Sum/Avg lanes use the pinned sequential `float_add_into` order; Avg numerator
and denominator are both accumulated and divided once at the end. Averaging
per-view Avg results is not equivalent when coverage differs or a view is culled.

The helper root must be new, external to both repositories, and point at a
verified pinned archive build. Preserve failed roots for diagnosis. `capture.json`
and `build-provenance.json` remain alongside the fixture source in that external
root; the checked-in JSON contains their portable hashes and captured tensors.
