# Native pre-step counter oracle

Offline observer for pinned `9a24f09927944a795e7ba1bd8243a625bf419479`. Calls
**exact** `increment_int32_inplace` then `fused_optim_3dgs_geometry` /
`fused_adam_step` in EngineOptim order over full allocated capacity. No host
rewrite of ages; no reference patches.

Environment (same capture profile as the FP32 optimizer oracle):

- `SPIRULA_REFERENCE_REPO`
- `MOLTENVK_DIR`
- (optional) `SLANGC` / `NINJA` only if rebuilding the shared backend

```sh
export SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio
export MOLTENVK_DIR=/Users/tfjiang/Projects/spirula-studio/build/MoltenVK-1.4.2-macos

python3 tools/native-step-counters-golden/build.py \
  --root /private/tmp/spirula-native-step-counters-oracle \
  --compile-build /private/tmp/spirula-native-optim-recapture/build \
  --out fixtures/train-optim/native-step-counters.json
```

`--compile-build` is a **read-only** prior pin backend used for libraries,
generated headers, and SPIR-V modules. This tool still archives and verifies
all 1,837 source files into `--root` and compiles/links its own observer.

Capture covers ≥3 prefixes with mixed imported ages and inactive capacity rows.
Counter decisions are exact; parameter/moment gates remain the optimizer
`2e-5+3e-5*|ref|` profile used by the Rust consumer.
