# Original Vulkan blur-tolerant SSIM oracle

Offline observer of pinned
`9a24f09927944a795e7ba1bd8243a625bf419479` for the **blur-tolerant** path
(`ssim_bt_blur` / `ssim_bt_bwd` / `ssim_bt_blur_adj`, `kSsimBlurTolerance`).

Captures:

1. **isolated_by_tolerance** — `fused_ssim_inplace_vk` at blur tolerances
   `{0.0, 0.5, 0.75, 1.5, 3.0}` (radius capped at 6). `0.0` matches plain
   SSIM; `3.0` exercises the radius cap. Cases include skinny `1×97` /
   `97×1` and cross-tile `49×25` plus the prior 2×3 / 17×13 set.
2. **default_composition** — evidence for RGB L1=.8 + blur SSIM=.2 via
   `compute_multi_scale_per_pixel_losses` (NaNs on exact/black/all-mask are
   RGB zero-MSE, not the SSIM primitive).
3. **effective_scale_count** — 135 calls to original
   `engine_resolve_num_loss_scales`, compiling the entire archived
   `EngineLoss.cpp` with its actual CMake command and dead-stripping unused
   functions. Thresholds override explicit levels; the implementation adds 2
   at the threshold, despite the header's +1 comment. No copied resolver.

Uses only checked-in observers under this directory (no absolute
`/private/tmp` probe binary fallbacks). Reuse validates real ar/SPIR-V magic
+ membership and a recorded build manifest inside **this slice's dedicated
root only** — never delete/relink libraries under the shared
`spirula-native-optim-recapture` oracle used by other accepted evidence.

```sh
export SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio
export SLANGC=/Users/tfjiang/Projects/spirula-studio/build/slang-2026.12.1-macos-aarch64/bin/slangc
export MOLTENVK_DIR=/Users/tfjiang/Projects/spirula-studio/build/MoltenVK-1.4.2-macos
export NINJA=/private/tmp/spirula-s00-oracle/artifacts/s00-tools/ninja
# Dedicated BT oracle root (fresh; do not point at shared optim-recapture).
python3 tools/native-ssim-bt-golden/build.py \
  --root /private/tmp/spirula-native-ssim-bt-oracle \
  --out fixtures/train-optim/native-ssim-bt.json
# Later recaptures of the same dedicated root may pass --reuse.
```

See [the Rust contract](../../docs/phase-5/native-ssim.md) and
[default loss](../../docs/phase-5/native-default-loss.md).
