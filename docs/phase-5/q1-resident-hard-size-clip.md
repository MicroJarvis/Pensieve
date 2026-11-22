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
is unavailable or growth, score accumulation, or noise needs the host.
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
statistics and noise still require staged execution. The reference fused
projection backward and Adam path remains open.
