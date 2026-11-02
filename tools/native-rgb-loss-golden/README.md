# Original Vulkan RGB/YUV training-loss oracle

This offline observer calls the unmodified
`compute_multi_scale_per_pixel_losses` entry at pin
`9a24f09927944a795e7ba1bd8243a625bf419479`. It uploads controlled colors,
same-resolution bool masks, six basic weights and upstream `RgbLoss=1`,
`RgbPSNR=0`; all other terms/perceptual weights are zero, with one scale.
It copies actual full RGB adjoints and raw `LossFull` maps. Scalar readout is
asynchronous: two identical calls with device synchronization flush the previous
result. This is not an Engine session, full training, SSIM or timing benchmark.

Sixteen cases cover individual RGB L1/L2, Y L1/L2, U/V L2, combinations,
partial/empty mask, exact-match/black, positive/disabled saturation, strict
threshold equality on either side, signed HDR and zero objective weights.
Float payloads are stored as u32 bit patterns, preserving original NaNs. Native
all-masked and exact-match cases have displayed loss/PSNR zero but NaN RGB
adjoints. Do not sanitize those fixture values or label them healthy.

The driver reuses the existing archive/build helper, checks all 1,837 source
files before and after execution, compiles against original backend objects,
and binds actual runtime SPIR-V/Metal, libraries, compiler, tools and adapter
log identities. It implements no loss or gradient formulas. C++/Python/MoltenVK
remain offline evidence tools, never Rust runtime dependencies.

Use the macOS environment described by
[the optimizer oracle](../native-optim-golden/README.md):

```sh
python3 tools/native-rgb-loss-golden/build.py \
  --root "$TMPDIR/native-rgb-loss-observation" --out recaptured.json
```

`--reuse` explicitly permits reconfiguring/rebuilding an existing verified
source archive root; this is not an independent clean-build claim. Keep raw
binary/objects/library/logs/shader dumps outside Git. Compare capture bits
separately from build-path-dependent provenance. See
[the Rust contract](../../docs/phase-5/native-rgb-loss.md).
