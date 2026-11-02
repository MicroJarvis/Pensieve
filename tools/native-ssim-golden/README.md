# Original Vulkan plain one-scale SSIM oracle

Offline observer of the pinned reference
`9a24f09927944a795e7ba1bd8243a625bf419479`. Two scopes are captured:

1. **isolated** (primary contract): includes archived
   `PerPixelLoss.cpp` into the observer TU with the exact
   `compile_commands.json` flags so anonymous-namespace
   `fused_ssim_inplace_vk` is callable without editing the reference tree.
2. **full_composition** (evidence only): calls
   `compute_multi_scale_per_pixel_losses` with `PerceptualLoss::Ssim`, one
   scale, all basic RGB/YUV weights zero, and `DensifyLossMapMode::SsimFull`.
   NaNs on exact/black/all-mask come from the RGB zero-MSE path, not from the
   SSIM primitive.

Both scopes record the SSIM scalar (flushed by a paired identical call), full
RGB adjoints under `dL_dmap = -w_ssim`, and the raw map
`w_ssim * (1 - per-pixel SSIM)`. Blur-tolerant, multiscale, S-CIELAB and FLIP
are out of scope. The driver reuses the accepted archive/build helper
read-only, checks all 1,837 source files before and after execution, and binds
actual runtime SPIR-V/Metal identities. It implements no SSIM formula.

```sh
export SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio
export SLANGC=/Users/tfjiang/Projects/spirula-studio/build/slang-2026.12.1-macos-aarch64/bin/slangc
export MOLTENVK_DIR=/Users/tfjiang/Projects/spirula-studio/build/MoltenVK-1.4.2-macos
export NINJA=/private/tmp/spirula-s00-oracle/artifacts/s00-tools/ninja
python3 tools/native-ssim-golden/build.py \
  --root /private/tmp/spirula-native-optim-recapture --reuse \
  --out fixtures/train-optim/native-ssim.json
```

`--reuse` permits an existing verified archive root. Keep raw dumps outside Git.
See [the Rust contract](../../docs/phase-5/native-ssim.md).
