# Native uniform B1 CPU oracle

Offline only, pin `9a24f09927944a795e7ba1bd8243a625bf419479`.
Calls exact `DataManager::next_train_step`, with nonzero explicit seed,
`cache_mode=CPU`, batch1, uniform, no progressive stages or validation fetches.
The observer supplies synthetic RGB files/camera metadata, not a copied schedule.
Seven cases cover singleton, pair, seven-image seeds42/7, UINT64_MAX, mixed
resolution groups and313images across multiple epochs; the raw standardized
MT19937-64 stream is captured separately for1000draws.

```sh
SPIRULA_REFERENCE_REPO=/path/to/pinned/reference \
MOLTENVK_DIR=/path/to/MoltenVK \
python3 tools/native-uniform-golden/build.py \
  --root /new/exclusive/oracle-root \
  --compile-build /verified/pinned/build \
  --out fixtures/train-optim/native-uniform-schedule.json
```

The helper reuses the existing sampler tool's verified git archive extraction,
checks every archived source file against the shared build's source root,
recompiles exact DataManager.cpp and the observer with its compile-command flags,
and records object/library/binary/compiler/libc++ header hashes. The external
build-provenance.json retains the full commands and reused-object hashes.
The checked fixture has portable hashes and no local paths. Reused static library
objects have the recorded shared-build provenance; this does not close the broader
S00 build-provenance audit. No Vulkan algorithm or reference runtime enters Rust.

CPU issue/consume order only: reference DISK can consume decode-completion order
and its scheduler also shares RNG with validation. This capture proves neither
DISK nor full TrainerSession parity. libc++ distribution/shuffle rules are part
of the explicit pinned arithmetic profile, not promises about every C++ STL.
