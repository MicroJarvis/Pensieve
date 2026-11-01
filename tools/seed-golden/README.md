# Pinned seed initialization oracle (P5-F02 / S03)

The offline observer calls **the actual `seed_splats` and `resolve_color`** in
`src/app/TrainerCore.cpp` archived at
`9a24f09927944a795e7ba1bd8243a625bf419479`. It also calls the archived exact KNN
header. No seeding formula is copied into the observer. `git archive` exports
the pinned source tree; the script compiles it freshly and dead-strips unused
trainer functions. No existing reference object, GPU/GUI library or live
reference build is linked, and no reference source is changed. This is an
offline development adapter; Rust has no C++/Python runtime dependency.

```sh
SPIRULA_REFERENCE_REPO=/path/to/reference \
  python3 tools/seed-golden/build.py > /path/to/candidate.json
cmp /path/to/candidate.json fixtures/train-init/seed-splats.json
cargo test -p spirula-train --test seed_initialization
```

Capture is explicitly the macOS clang/libc++ profile. C++ standardizes MT19937,
but not the distribution/shuffle sequences. The fixture records compiler and
libc++ identities, pinned source/tree hashes and observer hash. A different
standard library is a separate oracle, not automatically the same RNG stream.
The Rust numerical profile explicitly implements the captured operations,
including arm64 clang O3 float contraction; it does not invoke this observer.

Twenty cases include an empty-input rejection and nineteen tensor outputs:
cap/pick, single/repeated sources, duplicated rows, distant outlier, decimal
precision points, uniform gray/red branches, capacity padding, optional-value
fallback, SH degrees 0–4 and SB lobe layouts. Native f32 bit patterns (including
padding) and KNN distances are serialized as u32. MT19937 raw words and uniform/normal float samples each span 1,024 values;
seven-row and thousand-row shuffles check the independent RNG profile across
MT twist blocks and rejection sampling. The mixed SH4/eight-lobe/preallocated
case exercises the maximum stored color row alongside inactive capacity.

The observer also compiles the **unmodified `ColorSpec` struct and
`color_spec` inline block** extracted from the archived
`src/backend/vulkan/kernels/KernelCommon.h`. This small source seam avoids
pulling in unused device-buffer/Vulkan dependencies; it does not reimplement
the algorithm. The fixture pins both original headers and extracted seam by
hash. Seven requests (-1,0,1,2,3,4,99) per case give 140 active-basis
observations, checking that SH warmup never changes the stored stride or SB
offset. The production `ColorBasis.h` supplies stored SH/SB cell counts.

This oracle does not establish S00 provenance/production tensor acceptance,
full image/color preprocessing, full seeding-source selection, GPU training,
reference update trajectories, final PSNR/time or CLI/UI adoption. This slice's
CPU initializer rejects mismatched resolved point/splat color spaces rather
than silently bypassing their reference conversion. The production trainer
still needs model-count/capacity/SH ownership and memory-plan integration.
