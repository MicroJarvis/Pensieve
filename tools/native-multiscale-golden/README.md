# Original multiscale loss oracle

Offline observer for pinned `9a24f09927944a795e7ba1bd8243a625bf419479`
`compute_multi_scale_per_pixel_losses`. Checked-in `main.cpp` includes the
archived `PerPixelLoss.cpp` compile unit (no cloned C++ algorithm). Manager
`/private/tmp/*-reference` trees are evidence only and are refused as `--root`
or runtime inputs.

Checked-in fixtures (Rust tests use `include_str!` only):

- `fixtures/train-optim/native-multiscale-rgbl2.json` — 10 RGB L2 VJP cases
- `fixtures/train-optim/native-multiscale-default.json` — 128 default composition
- `fixtures/train-optim/native-multiscale-allmask.json` — 32 all-masked boundary
- `fixtures/train-optim/native-multiscale-underflow.json` — 16 dense FP32 FTZ tiny-residual
- `fixtures/train-optim/native-multiscale-sparse-underflow.json` — 16 sparse whole-reduce `/N` FTZ
- `fixtures/train-optim/native-score-map.json` — 304 plain/BT raw map cases, including interior low-variance mask/saturation witnesses

Production VJP is **not** the exact adjoint of masked mean pooling; see
`docs/phase-5/native-multiscale-evidence.md`. Gate remains `2e-5`. Current RGB
scalar only; do not claim whole-capture bit identity vs independent (scalar
rows may differ by 1 ULP).

## Read-only backend linkage

`--link-backend` never configures/relinks/deletes/writes the linked tree and
never calls `archive_source` on it. Acceptance requires:

1. Complete link-free source tree byte/file-set equal to the dedicated PIN archive
2. `build/CMakeCache.txt` with `CMAKE_HOME_DIRECTORY` = that backend `source/`
3. Prior `ssim-bt-build-manifest.json` matching recomputed options, slangc/ninja
   digests, library digests, ar membership, SPIR-V set, PerPixelLoss digest, and
   **normalized** `compile_commands.json` digest
4. `compile_commands` PerPixelLoss `file` path exists **under** the backend archive
   (external leaked paths are rejected)

Fixtures record exact observer `compile_command` / `compile_cwd` / `link_command`,
`multi_scale_loss.slang` + `fused_ssim.slang` digests, and the linked build
manifest digest.

## Recapture

```sh
export SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio
export SLANGC=.../slangc
export MOLTENVK_DIR=.../MoltenVK-1.4.2-macos
export NINJA=/private/tmp/spirula-s00-oracle/artifacts/s00-tools/ninja

python3 tools/native-multiscale-golden/build.py \
  --root /private/tmp/spirula-native-multiscale-oracle \
  --link-backend /private/tmp/spirula-native-ssim-bt-oracle \
  --mode default \
  --out fixtures/train-optim/native-multiscale-default.json

python3 tools/native-multiscale-golden/build.py \
  --root /private/tmp/spirula-native-multiscale-oracle --reuse \
  --link-backend /private/tmp/spirula-native-ssim-bt-oracle \
  --mode allmask \
  --out fixtures/train-optim/native-multiscale-allmask.json

python3 tools/native-multiscale-golden/build.py \
  --root /private/tmp/spirula-native-multiscale-oracle --reuse \
  --link-backend /private/tmp/spirula-native-ssim-bt-oracle \
  --mode rgbl2 --fd \
  --out fixtures/train-optim/native-multiscale-rgbl2.json

python3 tools/native-multiscale-golden/build.py \
  --root /private/tmp/spirula-native-multiscale-oracle --reuse \
  --link-backend /private/tmp/spirula-native-ssim-bt-oracle \
  --mode underflow \
  --out fixtures/train-optim/native-multiscale-underflow.json

python3 tools/native-multiscale-golden/build.py \
  --root /private/tmp/spirula-native-multiscale-oracle --reuse \
  --link-backend /private/tmp/spirula-native-ssim-bt-oracle \
  --mode sparse-underflow \
  --out fixtures/train-optim/native-multiscale-sparse-underflow.json
```

Invalid root, refused manager paths, incomplete/fake backends, or failed
compile/link/run exit nonzero and do not publish/corrupt `--out`. Dedicated
`--reuse` compares prior `multiscale-build-manifest.json` identity.

## Linkage negatives (temp trees only)

```sh
python3 tools/native-multiscale-golden/check_linkage.py
```
