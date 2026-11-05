# Offline split-batch observations

Pinned reference: `9a24f09927944a795e7ba1bd8243a625bf419479`. No production
Rust path invokes this C++/Python tool. It never edits the reference source tree.

```sh
SPIRULA_REFERENCE_REPO=<pinned-checkout> MOLTENVK_DIR=<static-moltenvk-root> \
python3 tools/native-batch-golden/build.py --kind schedule \
  --root <new-external-owned-directory> --compile-build <verified-archived-build> \
  --out fixtures/train-optim/native-batch-schedule.json

SPIRULA_REFERENCE_REPO=<pinned-checkout> MOLTENVK_DIR=<static-moltenvk-root> \
python3 tools/native-batch-golden/build.py --kind train \
  --root <another-new-external-directory> --compile-build <verified-archived-build> \
  --out fixtures/train-optim/native-split-batch.json
```

The compile-build must contain the pinned source build's compile_commands,
portable objects, SPIR-V modules and Vulkan/i18n static libraries. All archived
source files are compared byte-for-byte before reusing objects. Their hashes,
compiler flags, archive, compiler identity and link command are recorded in the
external build-provenance.json. The helper inherits the earlier archived build's
broader compiler/backend provenance assumptions; object hashes alone do not prove
a clean rebuild. Use the pinned native-optim-golden build for that prerequisite.

`schedule.cpp` calls actual CPU DataManager with no validation draws: N1/2/5/7/14/313,
B2/B3, three epochs, reversed source IDs. `main.cpp` runs the exact production
split or heterogeneous train-step object, redirects only its optimizer call to
an observation wrapper, then forwards original optimizer. It captures unscaled
summed gradients/max radii before optimizer and parameters/moments/ages/visits/
cleared gradients after optimizer **before densify**. SH1, three anisotropic
splats with nonunit quaternions, plain mean RGB L2, no score/appearance/growth,
FP32 and nonfused. The observer does not claim the full session recipe. `async_display_rgb_loss_bits`
records the original static AsyncReadout prior-result display; it is not a current
batch objective golden (the first observation can be zero).

B=1/2/3 homogeneous and B=2 heterogeneous captures are bit encoded f32. Actual
runtime SPV and Metal sources are dumped through MoltenVK; every runtime SPV
hash must occur among the reused archived build's generated SPV modules.
The root must be fresh and outside both repositories; unsuccessful roots remain
available for diagnosis. The fixture output path is explicitly chosen by the
caller and only written after capture/provenance checks pass.
