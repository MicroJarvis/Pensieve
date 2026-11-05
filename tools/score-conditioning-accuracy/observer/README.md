# Holdout observer protocol

`observer.cpp` is the frozen capture source for the 2560-point holdout. It calls
the **original** `normalize_clip_map_inplace_tensor` (no hand-written C++
pow/fit). Actual LCG seed variable `0x51eeda12` (=**1374607890**). The original
external capture JSON mislabeled seed as `1374603794`; that label is preserved
only as `raw_capture_reported_seed` metadata — do not treat it as the generator.

## Rebuild notes (offline, archived pin)

Reuse the existing Spirula archived-build helper pattern (same pin
`9a24f099…` as other golden observers). Do **not** reconfigure manager roots
from this tree. Point compile/link at an already-verified archive checkout and
MoltenVK, dump runtime `.spv`, and compare hashes to `build/spirv` — same
discipline as SSIM/optim goldens.

Checked-in fixture bits live in `../fixtures/holdout-2560.json`; rebuilding is
for audit reproduction, not required to run the Python checker.
