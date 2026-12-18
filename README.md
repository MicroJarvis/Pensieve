# Spirula Studio Rust

Rust rewrite of `/Users/tfjiang/Projects/spirula-studio`.

The target architecture uses:

- Rust for application, data, rendering, and training orchestration.
- Slint for the desktop UI.
- `wgpu` for portable GPU resource and pipeline management.
- WGSL for portable GPU kernels and render shaders.

The migration is intentionally staged. The architecture and compatibility
contracts are defined before feature work begins. See
[docs/project-plan.md](docs/project-plan.md) for the Chinese project plan,
[docs/phase-execution-plan.md](docs/phase-execution-plan.md) for the phase-by-phase
technical plan and acceptance matrix,
[AGENTS.md](AGENTS.md) for the working rules and execution contract, and
[docs/architecture.md](docs/architecture.md) for the target architecture.

The C++ repository remains the behavioral reference during migration. Its
pinned commit, toolchain and build/test entry points are recorded in
[docs/phase-0/reference-baseline.md](docs/phase-0/reference-baseline.md); set
`SPIRULA_REFERENCE_REPO` to locate the checkout (default `../spirula-studio`).

As of 2026-11-15, training comparisons directly build and run the pinned Spirula
C++ production program. Do not add or extend Python evaluation tooling. Establish
real C++/Rust training, evaluation and saved-output baselines before fixing actual
product differences; observer/provenance tooling is not a global prerequisite.
Existing tools and evidence remain preserved, without promoting unadmitted results.
See the [comparison rules](docs/agent/working-rules.md) and updated
[execution order](docs/phase-5/spirula-3dgs-execution-tasks.md).

As of 2026-11-17 the first milestone is
[FT: first default-medium training](docs/phase-5/first-training-milestone.md):
its acceptance target is a Rust Truck run with the pinned default medium
configuration for 30000 steps, growing splats, exporting PLY, and reaching
held-out PSNR within a frozen gate of the same-configuration C++ run. Strict
per-stage parity follows.

FT0 is frozen at `bf62618` and integrated by `82b1546` with three complete C++ runs and the
[quality gate](docs/phase-5/ft0-quality-gate.md).
[T01](docs/phase-5/t01-q1-resident-admission.md) enables Q1 optimizer residency
by default for eligible configured GPU steps. Steps that require staged
training continue to report their scheduling fallback.
[T02](docs/phase-5/t02-q1-resident-schedule.md) keeps regular medium Q1 steps
resident with revised MCMC noise and hard clipping enabled. The Metal Truck
diagnostic commits 72 resident steps and evaluates all 32 held-out views.
[T03](docs/phase-5/t03-q1-growth-and-host-memory.md) releases the dense host
parameters and moments during Q1 residency and materializes them on demand.
[T04](docs/phase-5/t04-q0-device-score-sync.md) keeps Q0 scores on the device
when the configured entry has no host score consumer and merges raster
validation into Adam publication.
[T05](docs/phase-5/t05-q0-raster-backward.md) retains the default raster
backward kernel after testing ballot and shuffle variants on Metal.
[T06](docs/phase-1/t06-unsafe-audit.md) limits workspace unsafe exceptions to
the audited platform calls in production and tests.
[C00](docs/phase-5/c00-step-baseline.md) records the default-medium Truck
300-step baseline, per-submission transfer and synchronization counts,
and an independent Metal timeline.
[C01](docs/phase-5/c01-rgb-buffers.md) reuses the RGB pixel buffers for host
appearance forward and replay and reads loss gradients directly during VJP.
[C02](docs/phase-5/c02-gpu-appearance.md) adds opt-in GPU appearance forward
with packed Raw RGB16 and C03 covers device replay and Appearance VJP.
[C04](docs/phase-5/c04-q1-device-chain.md) connects resident Q1 loss, appearance,
refinement scores and split update. [C05](docs/phase-5/c05-recording-contract.md)
adds the recording contract. [C06](docs/phase-5/c06-batched-step.md) batches the
resident Q1 training step and validates unified readback before publication.
[C07](docs/phase-5/c07-resident-refinement.md) keeps Q1 scoring, donor selection,
growth and MCMC noise on the GPU. [C08](docs/phase-5/c08-gpu-memory-lifetimes.md)
reuses training buffers across completed submissions and admits migration scratch
with the old and new resident slots. [C09](docs/phase-5/c09-bounded-input-cache.md)
adds bounded RGB8 target caching and ordered prefetch. Truck ordinary-step
upload fell by 74.13% on Metal. [C10](docs/phase-5/c10-fusion.md) compares
geometry and color fusion against split updates on Metal. Split remains the
default. Diagnostic fusion requires a timed, single-view resident Q1 step
with no pending readers of old parameters. [C11](docs/phase-5/c11-kernels.md) keeps the
64-thread grid backward kernel by default. The 8×8 and 16×16 variants remain
opt-in. Ordinary steps averaged 56.35 ms on M5 Max Metal, above the 50 ms
target. [C12](docs/phase-5/c12-path.md) verified per-step execution and transfers
on Metal. [C13](docs/phase-5/c13-default-medium.md) enables GPU appearance,
loss and VJP automatically on eligible resident Q1 medium steps. On M5 Max Metal,
Truck steps 102–201 averaged 100.28 ms versus 285.83 ms at baseline. Workloads
diverged, so these timings are diagnostic.
[C14](docs/phase-5/c14-appearance.md) applies PPISP and bilateral grid
regularization and AdaGrad on the GPU. Eligible batched warm steps read back
zero appearance gradients. Total readback fell from 73,916 to 152 bytes with
scoring and from 73,912 to 148 bytes in the ordinary control. Both use two
submissions, waits and maps. Cold steps, including reentry after a save, report
the host bridge. The accepted C14 revision preserves signed subnormal
values in PPISP color regularization and grid differences. A nonfinite total
variation sum skips that cell's regularizer while retaining the image gradient.
All 788 steps met the original per-channel tolerance, including the 184
previous parameter failures. Metal checks also passed the six original cases,
702 boundary cases, exposure regressions and all
nine verification gates.
[C15](docs/phase-5/c15-residency.md) verifies ordinary and noisy warm steps
with default appearance and Q1 at 136,029 and one million active rows under
4 GiB on Metal. Each used two submissions, two waits and two maps, with
148 bytes of readback on ordinary steps and 152 bytes with scoring.
Truck ordinary steps 102–201 averaged 38.02 ms. The revised worker checks
both model generations and migration buffers before updating appearance or model state.
The million-row growth probe rejected 4 GiB and 6,027 MiB at this check
and completed two expansions at 8 GiB. At one million rows with noise disabled,
the worker rejected relocation at 4 GiB after one 28-byte projection check.
At full capacity with zero noise, the six-step runs with all rows alive and
all rows dead both fit at 4 GiB. The latter sampled twice with zero eligible
donors and saved the model. With default noise it rebound at 6,005 MiB.
At a zero opacity cutoff with expiry disabled, the six-step run fit at
6,005 MiB with both alternate and consecutive refinement. The shared relocation
and growth allowance required 6,582 MiB. Recycled GPU buffers are cleared once per lease.
At full capacity each relocation consumes a distinct dead row and a live donor.
This bounds one million rows to 500,000 retained pairs. Both independent and shared
quotas fit at 6,011 MiB. The default CLI also completed six steps at 4 GiB with a
maximum-weight cutoff of one and zero noise. Both refinements sampled and reset
scores with zero eligible donors. The worker now carries the actual packed
raster peak through weight decay and checks host scores before an upload
that coincides with refinement. With a 20,000-step half-life, runs saving
every two, three, four or six steps completed at 4 GiB. When scores have
no history, the worker bounds the initial sigmoid from the active logits
packed before the update. With a cutoff of 0.999 and a 20,000-step half-life,
Truck finished six steps at 4 GiB. The ninth revision accounts for device
exponential error and representable FP32 results when bounding opacity
and raster weights. It also uses the packed Adam moments and update age
to bound motion over short windows. At 4 GiB the negative tail, 64 earlier
boundary patterns, five additional patterns, and the fixed and moving
opacity cases completed six steps. A high-logit control with the default
learning rate relocated 18,402 and 6,814 rows at 8 GiB in the eleventh revision.
The tenth revision uses the Adam bias correction at each update age and
accounts for the extra quantization on a noise-only rebind. It checks
projection visibility and score history separately, and budgets the sampling
buffers and retained pairs independently. At one million rows, the six-step
runs with the default opacity rate or sub-cutoff logits fit at 4 GiB.
The single-live-row case fit at 6,005 MiB.
The eleventh revision bounds opacity and scale through repeated noisy updates,
counts possible donors from the cold model and score history, and tracks the
logits written by actual splits. All nine cases returned by the tenth review
completed six steps and saved at their original budgets. With 20,034 high
logits, the first reservation left four bytes at 6,005 MiB. Adding one more
high logit exceeded that budget by eight bytes and stopped the step before
the update. All nine local gates passed. Independent review accepted the
eleventh revision with the conservative reservations recorded in e851.
[C16.01](docs/phase-5/c16-01-candidate.md) pins the two Release binaries,
checks all 255 Truck files and verifies the ordered 219/32 frame split at startup.
The startup guard rejects overlapping output paths and unexpected auxiliary
inputs before creating a run directory.
Full-length T07 training remains paused pending the remaining C16 checks.
[FT1](docs/phase-5/ft1-input-split.md) routes configured `spirula train`
through application to the native owner using real GPU capabilities, shared
input/split identity and managed stage budgets. FT1 landed at `432dc0c`.
The integration rerun passed all nine `verify` checks with GPU required.
[FT2 initialization and scheduling](docs/phase-5/ft2-initialization-schedule.md)
landed at `545d21f`. All 17 actual owner
initializations match all C++ golden tensors exactly, and required-GPU `verify`
passes 9/9 (360.5 s). Its final Metal Truck run commits 48 distinct frames at
cap64/SH3 with active SH 0→1→2→3, default inactive budget and auxiliary flags
preserved. Active progressive resolution remains explicitly unsupported.

FT3 landed at `1c3edc0`. It runs configured `spirula train` through `NativeTrainingWorker` and adds
an explicit held-out view diagnostic. On Truck, both C++ and Rust show falling
endpoint training loss and rising PSNR on `000001.jpg` over 4 to 48 steps.
The required-GPU `verify` passes 9/9 (395.7 s). See the [FT3 record](docs/phase-5/ft3-native-training-worker.md).

FT4 adds default PPISP and RGB bilateral-grid correction to the configured FP32
training path. Metal Truck runs complete 4 and 48 steps within the 512 MiB
host/device bounds and raise held-out PSNR from 6.49 to 10.91 dB. The configured
trainer also accepts same-resolution PNG16 depth and RGB8 normal supervision
on unwarped pinhole cameras, with optional geometry grids. The default
quantized/fused comparison remains open.
See the [RGB record](docs/phase-5/ft4-native-appearance.md) and
[geometry record](docs/phase-5/ft4-geometry-appearance.md).

The FT1 CLI completed 48 real-Metal Truck steps over 48 distinct original
979×546 frames, plus a two-step identity/setup check: cap64/SH2, 219 train /
32 held-out, default auxiliary flags left true, LR horizon 30000. Host/device
caps stay 512 MiB each. Config/JSON, COLMAP/prepare, plan/integrity,
loader/decode/cache and compute stages admit typed payloads before allocation;
B1 reclaims only actually released, unpinned LRU RGB cache before loss
allocation. This fixes the preserved step-37 cache-pressure failure.
Allocator/RSS, opaque BTree nodes, Arc controls, stacks and driver internals
are outside this managed-payload contract.

Run length is `num_iterations` (`--steps` overrides that only); `max_steps`
stays the LR horizon. Formal guards require explicit no-noise,
`refine_every=0`, `steps_per_save=0` and disabled unsupported later features.
Default `load_masks`/`load_depths`/`load_normals` may remain true after
dataset-dependent absent/inactive aux admission; source headers must prove
JPEG/PNG RGB8. Unsupported active inputs and default-medium quantization
reject explicitly. Million-capacity FP32 setup rejects before GPU/model
allocation at 805,162,148 > 536,870,912 bytes. Historical schemas/digests,
`train --out` and the cap32/SH1 diagnostic remain compatible. These restricted
runs support early training diagnosis. FT4–FT8 cover appearance, growth,
quantization, formal evaluation, export and default-medium acceptance.

The training target is full behavioral coverage of the pinned Spirula **3dgs**
strategy, including initialization, sampling/schedules, losses, optimizer,
appearance, quantization, revised/MCMC refinement, evaluation and full resume.
The [detailed implementation plan](docs/phase-5/spirula-3dgs-parity-plan.md)
defines 28 slices and separate coverage, numerical, RNG and product gates.
The final paired benchmark requires held-out PSNR at least as high as Spirula
and complete training wall time no longer than Spirula on every scene.
**P5-F02 remains current**; existing SH0/L2 training, CLI train/resume and Slint
frame probes are partial implementations, not full strategy parity. P5-F02 is
split into seven internal milestones (M1–M7) with acceptance criteria in
[docs/phase-5/p5-f02-milestones.md](docs/phase-5/p5-f02-milestones.md); the
75 global feature IDs are unchanged. A fresh
p5-f02 parallel work and review plan is recorded in
[docs/phase-5/parallel-development-plan.md](docs/phase-5/parallel-development-plan.md).
pinned reference build has been identified locally; strict provenance validation,
consumer coverage and replayable tensor goldens remain the first implementation
gate. Section 5.2 of the plan gives the initial A–H implementation tasks, and
section 7.1 fixes formal metrics to pre-quantization float images and mean
per-image PSNR. Earlier PNG benchmarks remain diagnostic results.

The opt-in native-owner session now has [integrity regressions](docs/phase-6/native-owner-session-integrity.md)
for run ownership, dropped notifications, repeated start/stop and worker teardown.
The session exposes a read-only owner snapshot; training admission stays on its
command mailbox. This does not replace the default worker or complete the UI.

The [commit-level task book](docs/phase-5/spirula-3dgs-execution-tasks.md)
defines 52 subtasks with code seams, state migrations and acceptance tests.
The shared [formal float evaluator](docs/phase-5/native-eval-metrics.md)
(`NativeEvalMetrics`) computes caller-supplied float pairs with native f32 PSNR
returns and double scene aggregation; it does not own sampler, model, RNG, loss,
or held-out rendering, and
does not claim complete training quality or timing parity.
A [read-only committed-model held-out diagnostic](docs/phase-5/native-fixed-view-eval.md)
now renders a prepared eval index through the native CPU/GPU forward and this
metric seam without consuming training state. The [application/CLI endpoint](docs/phase-5/native-endpoint-eval.md)
exposes it via explicit `--eval-index` on `train-native-owner`; default appearance,
full evaluation and UI metric integration remain pending.
The current training work also includes a [raster score consumption seam](docs/phase-5/native-raster-score.md)
that reduces the reference pixel score map into per-splat Max/Sum/Avg statistics;
it uses the original alpha cutoff and 8×8 local f32 partials, with direct
CPU/GPU-to-original checks at abs 2e-5. The opt-in owner now publishes
[step-bound raw raster diagnostics](docs/phase-5/native-owner-score-binding.md)
from its actual forward/loss transaction, with source model/frame/step identity
and rollback. Conditioning and default densify worker integration remain pending.
The [reference source gate](docs/phase-5/reference-source-identity.md) now validates
linked worktrees and raw tracked bytes; invalid supplied references fail `verify`.
[Fresh CMake receipts](docs/phase-5/reference-build-identity.md) bind the initial
production CLI and host observer profile. [Strict typed oracle manifest](docs/phase-5/typed-oracle-manifest.md) now binds bounded typed seed/config/step observations. [Safe offline capture](docs/phase-5/safe-oracle-capture.md)
bounds raw streams and atomically publishes the admitted host observer output. The
[common reference guards](docs/phase-5/reference-config-admission.md) now reject
unsupported configuration branches before new plans or training execution;
archived plans retain their decoding and digest semantics.
The [reference field ledger](docs/phase-5/reference-field-ledger.md) now indexes
all 251 declarations against typed host AST references and reviewed Rust source
reads; runtime branch activation and downstream engine coverage remain open.
[Session resolution admission](docs/phase-5/reference-session-resolution.md) also
checks enabled automatic/manual schedules before training allocation, backed by
91 production session observations.
[Typed production-stage observations](docs/phase-5/production-stage-oracle.md) now
record a real six-step FP32/nonfused CPU/B1 session, two growths, finite stage
states and all raw checkpoint arrays. Rust validates 1,242 typed segments and
recomputes same-seed noise. Identical sampler frames still produce 84 differing
channels in the final capture, including appearance checkpoint differences up
to 0.08. Full RNG state/order, wider production coverage, Rust trajectory replay
and frozen acceptance tolerances remain required; P5-F02 stays current.
[Production sampler state](docs/phase-5/production-rng-state.md) now adds the actual
312-word MT19937-64 state, groups, epoch schedule and cursor at 36 session
boundaries. The existing Rust uniform sampler matches 22,464 continuation outputs
and actual frame consumption in this CPU/B1/no-validation profile; other RNG
sources, DISK queues and full trajectory replay remain open.
[Production growth sampling](docs/phase-5/refinement-sampling.md) now records the
actual weight/key/sort/donor buffers for two revised growths per session and
five original operator probes. Independent Rust CPU replay matches all 2,385
keys within the frozen operator gate and the complete discrete order exactly;
device refinement, relocation/MCMC and the full trajectory remain open.
[WGSL weighted sampling](docs/phase-5/gpu-weighted-sampling.md) now generates
keys and performs the complete stable radix sort on GPU, matching the original
21 draws and 2,385 keys with exact discrete order. Staged readback, resource
bounds and failure/retry are verified; model growth and migration remain open.
The [production sampling evidence](docs/phase-5/sampling-order-evidence.md)
also shows that the reference's default disk cache consumes completed decode
jobs in completion order: a controlled sampler seed alone does not fix consumed
frames. The opt-in owner now uses the [native uniform/B1 issue schedule](docs/phase-5/native-uniform-schedule.md)
with persistent MT19937-64 and shape-group state. CPU/no-validation diagnostics
and default disk semantics have separate gates. The restricted
[homogeneous split-batch owner](docs/phase-5/native-split-batch.md) now consumes
B2/B3 steps and shuffled short tails with one FP32 update and complete source IDs,
plus homogeneous LossFull Max/Sum/Avg DeviceF32 score fold and transactional
publication. The [heterogeneous uniform extension](docs/phase-5/native-heterogeneous-batch.md)
now consumes packed cross-group tails through the same owner and application bridge;
[render-floor batch policy](docs/phase-5/native-render-batch-policy.md) shares native
frustum/quantile batch sizing with transcript admission;
conditioned/learned maps and GPU-resident accumulation remain open;
Rust's ordered prefetch must be recorded as a difference until parity is proven.

The [configuration oracle](tools/strategy-golden/README.md) now checks all 251
effective fields across sixteen preset/override cases, including the reachable
hidden `academic-baseline` preset. Explicit user fields survive preset expansion.
The [native owner](docs/phase-5/native-model-owner-step.md) now binds all 251
effective config fields to the admitted plan before initialization and update.
Complete training memory admission remains open; these configuration checks
do not establish executable strategy parity. [Prepared RGB8 input](docs/phase-5/prepared-dataset.md)
now binds production training/resume to content and verifies the exact bytes
decoded on cache misses. Auxiliary/preprocessing identity and the observed
[default-isotropic GPU continuation difference](docs/phase-5/isotropic-update-evidence.md)
remain open; controlled tests localize near-zero VJP amplification without
closing reference optimizer or resume parity.

[Plan compatibility](docs/phase-5/train-plan-compatibility.md) preserves the
three historical schema-1 writer contracts, schemas 2–4 and matching checkpoint digests.
New plans use schema 5 (GPU loss and typed snapshot budgets); re-admission is explicit and does not rewrite checkpoints.
The [render resource query](docs/phase-5/render-resource-bounds.md) shares byte
bounds with actual execution and separates total peaks from per-buffer limits;
[step memory admission](docs/phase-5/owner-memory-admission.md) now uses those
bounds and actual f64 payloads. The [default GPU worker](docs/phase-5/worker-gpu-loss.md)
now dispatches configured RGB/YUV, SSIM and multiscale loss kernels; host transfers
and host Adam remain until resident training is integrated. Complete initialization/loader/growth/snapshot
memory coverage remains open.

[Reference seed math](docs/phase-5/seed-initialization.md) now implements
cap/repeat/pick, exact KNN, model RNG and native SH/SB initialization layouts
against 20 pinned source cases. The [native model contract](docs/phase-5/initialized-model.md)
retains all f32/WXYZ arrays, SH/SB identity and inactive capacity without tensor copies.
The [point-to-splat color conversion](docs/phase-5/seed-color-conversion.md) now
handles all 3,600 pairs of reference gamut/transfer/encoding profiles during
CPU initialization; model v2 retains the target color space.
The [native render consumer](docs/phase-5/native-color-rendering.md) now uses
initialized f32 SoA models for real CPU/GPU SH0–4/SB0–8 pixels and full-capacity
gradients, preserving raw WXYZ storage and stored/active color layouts. The
[projection correction](docs/phase-5/projection-normalization.md) normalizes WXYZ
at the production projection boundary and includes normalization in its VJP,
verified against original Vulkan forward/backward launches. It remains a
bounded stage path with upload/readback; the production training loop and
production native optimizer/lifecycle admission are still open.
Production model-count/capacity/full-color/SH and
plan admission integration remain open; the training entry still uses its
older uniform initialization.

The [native fp32 optimizer oracle](docs/phase-5/native-optimizer-oracle.md)
now pins 17 real Vulkan/MoltenVK update cases and the observed post-scale
buffer-read timing of SAM/score on Apple GPU. The [native FP32 update](docs/phase-5/native-fp32-update.md)
now updates the same initialized owner on CPU/GPU, with 17 short and 17 long
trajectory cases, full-color moments and transactional failure handling.
CPU Metal trajectory checks take explicit runtime device pow inputs; the known
host-only step-29 divergence remains recorded. The
[native step schedule](docs/phase-5/native-step-schedule.md) resolves scalar
LR/reg/eps/active SH from effective TrainConfig and drives real GPU updates,
while rejecting default quantized/fused/per-splat modes. Production lifecycle
admission, persistent training, default quantization and full strategy
quality/time acceptance remain pending.

The [native view-radius statistics](docs/phase-5/native-view-radius.md) now come
from real CPU/GPU projection with a full-capacity borrowed iterator. Original
Vulkan samples cover per-camera radii, max accumulation, culls and preserved
prior values. This is dimensionless support-sphere radius, separate from pixel
footprint; native optimizer SAM/screen integration remains open.

The [basic native RGB/YUV loss](docs/phase-5/native-rgb-loss.md) now has original
Vulkan scalar/map/adjoint samples and CPU/GPU execution connected to native
render backward. It uses channel means and explicit mask/saturation semantics.
[One-scale SSIM](docs/phase-5/native-ssim.md) covers plain and blur-tolerant
isolated `fused_ssim_inplace_vk` (CPU/GPU/oracle) with the same
render→backward wiring; exact/black/all-mask and near-match SSIM≈1 stay finite.
[Default L1+.2 blur SSIM](docs/phase-5/native-default-loss.md) is consumed by
the native model-owner step, bound to the admitted loss config and the actual
frame's automatic scale policy. Effective multi-scale inputs reject explicitly.
Full RGB+SSIM composition NaNs remain RGB
zero-MSE evidence only. Multi-scale, SCIELAB/FLIP and resident reduction remain
open.

CPU linear algebra uses `nalgebra` directly for vectors, matrices, quaternions,
and linear-system solves. Standalone validation and row-major/WXYZ conversion
functions preserve the repository's finite-value and serialization contracts.

Phase 0 and Phase 1 are complete. P2-F01–P2-F07 (adapter negotiate, device/
queue/context, buffer/texture/readback, shader/pipeline/affine compute, GPU
errors / diagnostic events, headless compute smoke, minimal CLI package) are
complete; early P6-F07 (Slint/wgpu display-path;
[docs/phase-6/presentation-path.md](docs/phase-6/presentation-path.md)) is
complete; P3-F01 through P3-F08 (camera, image orientation/mask, COLMAP,
Nerfstudio/Metashape, scene transform/region, splat PLY, checkpoint metadata,
and bounded training data loading; see
[docs/phase-3/README.md](docs/phase-3/README.md)) are complete; P5-F08
validated executable TrainPlan and capability checks are complete (see
[docs/phase-5/train-plan.md](docs/phase-5/train-plan.md)); P4-F07 training
forward state and visible/full index mapping are complete (see
[docs/phase-4/training-forward.md](docs/phase-4/training-forward.md)); the current feature
is **P5-F02**. Phase 2 exit is not closed
(surface present still unverified) — **P2-F08** owns that remaining condition
and is the only unstarted Phase 2 ID
([docs/phase-2/gpu-surface-present.md](docs/phase-2/gpu-surface-present.md)).
Phase 0 evidence is in
[docs/phase-0/exit-report.md](docs/phase-0/exit-report.md).
Phase 1 records are in
[docs/phase-1/exit-report.md](docs/phase-1/exit-report.md);
P1-F07 bindings are [docs/phase-1/application.md](docs/phase-1/application.md);
P1-F08 bindings are
[docs/phase-1/performance.md](docs/phase-1/performance.md);
P1-F09 bindings are [docs/phase-1/cli.md](docs/phase-1/cli.md);
P2-F01 bindings are [docs/phase-2/gpu-adapter.md](docs/phase-2/gpu-adapter.md);
P2-F02 bindings are
[docs/phase-2/device-context.md](docs/phase-2/device-context.md);
P2-F03 bindings are
[docs/phase-2/gpu-resources.md](docs/phase-2/gpu-resources.md);
P2-F04 bindings are
[docs/phase-2/gpu-pipelines.md](docs/phase-2/gpu-pipelines.md);
P2-F05 bindings are
[docs/phase-2/gpu-diagnostics.md](docs/phase-2/gpu-diagnostics.md);
P2-F06 bindings are
[docs/phase-2/gpu-smoke.md](docs/phase-2/gpu-smoke.md);
P2-F07 bindings are
[docs/phase-2/cli-package.md](docs/phase-2/cli-package.md).
The single local verification entry is:

```bash
cargo run -p spirula-xtask -- verify
```

That command runs fixture and document checks, workspace policy (lint
inheritance, target architecture path edges, declared feature combinations,
CLI dependency shape), and the fixed `fmt` / `check` / `test` / `clippy` gate
with compile steps pinned to the rustc host via `--target`. Details:
[docs/phase-1/workspace-checks.md](docs/phase-1/workspace-checks.md).

P1-F01 through P1-F04 live in `spirula-core`. P1-F05 (atomic publish, temp
harness, config filesystem save/migration) lives in `spirula-io`; see
[docs/phase-1/atomic.md](docs/phase-1/atomic.md). Full lenses, scene files, and
splat files stay in P3. Checkpoint bundle markers stay in P5-F05.
`spirula-application` (P1-F07) owns the headless session, bounded commands,
control history, and workers; preview uses the render-owned headless GPU
facade and IO request/PNG adapters; presentation keeps its narrow GPU edge.
P1-F08 adds versioned performance reports and the `spirula-perf-sample`
binary in `spirula-core`/`spirula-io`. `spirula-cli` is the P1-F09 process
adapter (help/capabilities, fake probe, SIGINT, optional disk diagnostics);
real headless GPU preview is available (P4-F06); P4-F07 supplies CPU and real GPU
training-forward saved state and P4-F08 supplies the CPU raster/compositing
VJP reference. A bounded GPU training path with host L2/Adam and early CLI/UI
probes exists; complete reference training strategy parity remains pending.
Plan current work is **P5-F02** in
[docs/project-plan.md](docs/project-plan.md) (S06–S07 score-map and
[pixel→per-splat raster score](docs/phase-5/native-raster-score.md) with
DeviceF32 f32 reduction lanes). GPU diagnose (enumerate,
`--device`, `--resources`, or `--compute`) and smoke (`spirula-gpu-smoke`;
not application/train/UI readiness; surface remains honest unsupported / not a
present-pass claim). Minimal portable package (owner `spirula-xtask`; no signed
installer; CLI does not gain a GPU edge; macOS tested, Linux untested on host,
Windows publish unsupported):
`cargo run -p spirula-xtask -- package --out /tmp/spirula-cli-pkg` then
`package-check` / `package-run`. Smoke alone:
`cargo run -p spirula-gpu --bin spirula-gpu-smoke -- --all`.

The [OOOSplat / Brush review](docs/research/ooosplat-brush-review.md) informs
planned early session/CLI delivery, differentiable rendering, resource budgets,
validated execution plans, full-state resume and packaging. Detailed acceptance
is indexed in [development gates](docs/development-gates.md). These are pending
features; the implementation status above remains authoritative. Brush is an
offline reference and does not change the Rust/Slint/wgpu/WGSL runtime stack.

P4-F03 is complete: [projection/tile contract](docs/phase-4/projection-tiles.md)
records real headless GPU projection, inclusive scan, preflighted pair emission,
C++ fixture parity and resource evidence. P4-F04 is complete:
[stable GPU radix and conic coverage](docs/phase-4/sort-raster.md), including
487500-pair GPU projection→sorting→coverage parity and resource evidence.
P4-F05 is complete: [GPU compositing and ray depths](docs/phase-4/compositing-depth.md)
adds front-to-back RGB/alpha, expected and median depth, explicit GPU clears,
independent goldens and resource/failure proof. P4-F06 is complete:
[readback and CLI preview](docs/phase-4/preview-output.md) connects real GPU
output to opaque RGB8 PNG through the shared session, with atomic publication,
cancellation, resource recovery and a source-free runnable package sample.
Required-GPU verify passed **8/8 (80.1 s)**; the reviewed commit also passed
clean archive packaging and isolated preview/smoke. P4-F07 adds the versioned
CPU/GPU training-forward state, visible/full mapping, Save/Recompute policy,
request identity and allocation preflight. P4-F08 has multilayer CPU numerical
VJP checks, including production cutoff/early-out and normalized depth.
P4-F09 adds CPU and real GPU
projection/covariance/normalized-quaternion/log-scale/logit/SH0 parameter VJPs,
validated against every stored parameter. P4-F10 completes GPU raster backward,
full-source gradient aggregation and refinement statistics.

P4-F10 passed all six real-GPU focused tests and the complete required-GPU
workspace verification (8/8, 96.7 s) on Apple M5 Max / Metal. Portable u32 CAS
accumulation has measured floating-point variation and explicit resource bounds.
P5-F01 owns bounded training worker scheduling; P5-F02 owns the CPU loss/VJP/Adam
reference chain and GPU forward/backward with host updates. An opt-in
[resident FP32 optimizer loop](docs/phase-5/native-resident-loop.md) now keeps
packed parameters/moments/counters on GPU across warm steps and restores after
post-write faults; full resident forward/loss/VJP integration, checkpoint
semantics and interactive training UI remain pending.

An early integration probe now connects the real GPU training slice to a Slint
host-frame window; see [docs/phase-6/training-preview.md](docs/phase-6/training-preview.md).
