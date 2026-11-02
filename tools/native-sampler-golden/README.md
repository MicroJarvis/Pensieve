# Native sampler issue/complete/consume oracle

Offline observer for pinned `9a24f09927944a795e7ba1bd8243a625bf419479`.
Calls exact `DataManager::next_train_step` under CPU and DISK cache modes with
a controlled seed. DISK cases annotate ready-queue out-of-order
complete/consume on the observed issued frames (source `publish_if_done`
semantics); this is not claimed issue-order equivalence.

```sh
export SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio
export MOLTENVK_DIR=/Users/tfjiang/Projects/spirula-studio/build/MoltenVK-1.4.2-macos

# pack pinned csrc_portable objects from a verified shared build once
ar rcs /tmp/libcsrc_portable.a \
  $(find /path/to/pin-build/CMakeFiles/csrc_portable.dir -name '*.o')

python3 tools/native-sampler-golden/build.py \
  --root /private/tmp/spirula-native-sampler-oracle \
  --compile-build /path/to/pin-build \
  --portable-archive /tmp/libcsrc_portable.a \
  --out fixtures/train-optim/native-sampler-trace.json
```

GPU is not required for this slice.
