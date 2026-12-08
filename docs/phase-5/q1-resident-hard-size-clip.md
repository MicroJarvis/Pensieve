# Q1 resident hard size clipping

The C++ reference is `9a24f09927944a795e7ba1bd8243a625bf419479`.
`src/app/TrainerCore.cpp:647–650` supplies the screen limit, hardness, and
`max_world_size * train_frame_scale`. Medium defaults to a screen limit of
`0.3`, hardness `1.5`, a soft penalty of `1.0`, and an infinite world limit.
`src/engine/EngineTrainStep.cpp:262–306` runs Adam before densification.
`src/engine/EngineDensify.cpp:328–343` runs hard clipping every step when the
penalty is disabled or `refine_every <= 0`. With a positive penalty and
cadence, clipping runs on multiples of `refine_every`, even after growth
ends. `src/app/TrainerCore.h:260` initializes the C++ step to zero, so
the cadence includes the first training update.

`src/backend/vulkan/shaders/densify.slang:168–197` uses the pre-update
normalized projection radius. For a finite screen limit, it subtracts
`ln(min(radius / max_screen_size, hardness))` from all three post-Adam log
scales when the ratio after capping exceeds one. It then caps each log
scale at the log of the scaled world limit when that limit is finite. The
engine supplies a null opacity pointer. Culled rows have zero radius and
still receive a finite world cap.

The fixed-topology B1 Q1 codec applies the hard clip while restoring the
Adam candidate. The clip writes only the three geometry scale words in the
inactive FP32 slot. It leaves the packed SH and Adam payload identical to
the unclipped update. The codec validates the candidate before packing and
again after restore and clip. The owner advances the FP32 and packed slots
together after validation and the final cancellation gate. A failed or
cancelled step retains the previous slots for render, export, and retry.
The staged Q1 path uses the same cadence and limits when resident execution
is unavailable or the schedule enables noise.
Configured Q1 admits positive finite world limits. The owner computes the
scaled bound in f32 and passes its logarithm to the GPU. A scale factor
that rounds the bound to zero is rejected during owner setup. A scaled
bound of positive infinity disables the world cap, as in C++.

Acceptance covers a capped screen ratio, an uncapped ratio, a culled row,
world capping after screen shrinkage, disabled clipping, and invalid
candidate rejection. The codec regression compares packed bytes and
untouched row fields and checks the previous publication after failure.
The owner regression compares staged and resident on cold entry and warm
steps with RGB appearance, then materializes the clipped model.
Formatting, the Release build, and four focused clipping regressions
passed, including the Metal codec and owner tests.

The Release CLI ran the full Truck dataset for 12 steps with Medium Q1,
PPISP, bilateral grid, and hard screen clipping. Both variants used seed
42, a 4 GiB budget, and the same 32 held-out views. Growth and noise were
disabled, and both variants executed split projection backward and Adam.

| Metric | Staged | Resident |
| --- | ---: | ---: |
| Training time | 10.847 s | 4.752 s |
| Steps 2–12 mean | 861.27 ms | 325.45 ms |
| Step 12 submits / waits / maps | 19 / 19 / 20 | 7 / 7 / 8 |
| Step 12 readback / resident state | 276.68 MB / 0 B | 63.94 MB / 393.02 MB |
| Peak process memory footprint | 2.110 GB | 2.178 GB |
| Held-out PSNR / SSIM / L1 | 10.00149 / 0.38664 / 0.26467 | 10.00176 / 0.38669 / 0.26466 |

The run logs, configurations, binary hashes, and metrics are in
`artifacts/ft8-q0-q1-clipping-loss-6H6byA/`. Default Medium's growth
steps still use staged execution while their schedules enable noise. The
reference fused projection backward and Adam path remains open.

## Refinement in a resident Q1 window

With noise disabled, a B1 Q1 resident step conditions the loss map on the
host and reduces it with the existing GPU raster score path. The warm Adam
submission reads 12 extra bytes per active row for previous opacity, next
opacity, and visits. The owner uses the same score fold as staged refinement
and publishes it with the validated Adam slot.

On scheduled growth, the owner reads the post-Adam, post-clip candidate and
its packed Q1 state. The existing LAS and sampler migrate model, score,
moments, and counters. A changed topology gets two new FP32 slots and two
new packed Q1 slots. The budget includes the existing window, the new
window, and the uploads and validation. The seed upload preserves the
canonical packed bytes. The GPU restores and validates the new rows before
the owner publishes them. Cancellation preserves the old window and the
sampler position.

In the pinned C++ source, `src/engine/EngineForward.cpp:214` clears radii
across capacity. The LAS split leaves them in source-index order.
`src/engine/EngineDensify.cpp:611` dispatches noise over the grown count, and
`src/shaders/densify.slang:65` skips nonpositive radii. Appended rows keep
positive zero, and relocated destinations keep their pre-update radius.
The staged noise loop continues to use the pre-growth count.

The Metal test exercises growth from 255 to 262 to 269 active rows, one
relocated destination, a separate relocation-only event, and a scheduled
event at capacity that clears both draw accumulators and retains maximum
weights. It compares the committed sampler, refinement report, ages, and
score sample counts with a staged Metal owner. Once the model inputs
diverge across optimizer paths, the test reports the maximum score delta.
The pinned C++ sampling fixture supplies exact draw order and donor
indices. Its existing finite key tolerance applies to that fixture.

The growth preflight charges the staged model, lifecycle, and score
workspace throughout three phases. Readback covers one FP32 payload plus
the packed payload and its reconstructed host storage. Re-encoding
covers the old reconstruction, a new packed candidate, and its encode
tiles. Rebinding covers the live new storage, its serialized packed copy,
and the FP32 rows used to seed the new slot. The maximum of these phase
peaks is added to the Adam and publication workspace. Explicit
precommit budget refusals allow the worker to materialize the prior
window and try the staged step once. Active noise uses the staged path.

The warm fixture checks equal published device rows and packed bytes
after a budget refusal, a rejected rebind validation status, and
cancellation after rebind verification. It checks sampler rollback and
single publication on retry. The worker exercises the overlap with the
same 280 KiB optimizer-phase limit on both paths. The resident preflight
refuses the allocation and the staged retry grows to 262 active rows.

```sh
RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin SPIRULA_REQUIRE_RENDER_GPU=1 \
  SPIRULA_RESIDENT_LEVEL1=1 cargo test --locked -p spirula-train --lib \
  gpu_resident_refinement_rebinds_twice_across_q1_blocks -- --nocapture
```
