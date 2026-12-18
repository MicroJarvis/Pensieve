# P0-F03: capability matrix

Every capability observed in the reference tree (`9a24f099`) is listed with
its reference source, input, output, compatibility assumption, verification
method, owner crate and current state. "Owner" is the Rust crate that must
implement the capability, not the crate that merely consumes it.

States: `未开始` (no Rust implementation), `进行中`, `已完成`, `阻塞`. All
rows began as `未开始` in Phase 0; subsequent implementations are recorded
below. The target feature in the verification column is the completion gate.
The 2026-10-25 prospective additions follow [development gates](../development-gates.md);
P5-F08/C-TRN-09 is the first completed addition and the remaining prospective
rows stay `未开始`.

Reference citations are `path:line` in the reference checkout. Fixture names
refer to [fixtures.md](fixtures.md).

## Data and formats

| ID | capability | reference | input | output | compatibility assumption | verification (target) | owner | state |
|---|---|---|---|---|---|---|---|---|
| C-DATA-01 | dataset auto-detection | `src/data/parsers/ColmapParser.cpp:1019-1062` | directory | format id | `transforms.json` > COLMAP > Metashape; COLMAP wins with fallback | fixture dataset + P3-F03 | `spirula-io` | 已完成 |
| C-DATA-02 | COLMAP cameras/images/points text | `ColmapParser.cpp:616-795` | `cameras.txt`, `images.txt`, `points3D.txt` | `ParsedDataset` | 18 model names, `.bin` preferred, points optional | `fixtures/dataset/tiny-colmap` + P3-F03 | `spirula-io` | 已完成 |
| C-DATA-03 | COLMAP binary records | `ColmapParser.cpp:616-621` | `.bin` | same as text | byte layout identical to COLMAP; no rewrite | P3-F03 golden | `spirula-io` | 已完成 |
| C-DATA-04 | Nerfstudio `transforms.json` | `NerfstudioParser.cpp:419-560` | JSON + images + optional PLY | `ParsedDataset` | `applied_transform` inversion; per-frame intrinsics | fixture transforms + P3-F04 | `spirula-io` | 已完成 |
| C-DATA-05 | Metashape XML/PSX | `MetashapeParser.cpp:385-785` | XML/ZIP tree + PLY | `ParsedDataset` | converted through a Nerfstudio-shaped meta; component selection | P3-F04 | `spirula-io` | 已完成 |
| C-DATA-06 | train/eval split | `DatasetCommon.cpp:196-260` | camera names + config | index lists | `all/fraction/interval/filename`; empty eval legal, empty train error | P3-F03 unit tests; [FT1 formal input](../phase-5/ft1-input-split.md) binds interval-8 into prepared/plan identity and verifies Truck 219 train / 32 held-out | `spirula-io` | 已完成 |
| C-DATA-07 | image decode (PNG/JPEG/BMP/TGA/EXR/TIFF) | `DataManager.cpp:447-518`, `DataManager.h:14-22` | file | RGB array | 8/16-bit PNG (incl. LumaA16→U16), float EXR/TIFF preserved as F32; BMP CORE+INFO probe; budgets before alloc | fixture image + P3-F02; [FT1 bounded RGB8 route](../phase-5/ft1-input-split.md) fits intrinsics to original image dimensions, admits absent aux and typed loader/decode/cache payloads; 48 real-GPU Truck commits plus three-epoch cache turnover regression, broader formal dtypes/resampling remain unsupported | `spirula-io` | 已完成 |
| C-DATA-08 | masks and alpha | `DataManager.cpp:521-615`, `ImageProbe.cpp:60` | aux files / alpha | binary mask | white keeps, alpha >= 128 keeps, flip/offset optional; nonfinite offset rejected | P3-F02 fixtures | `spirula-io` | 已完成 |
| C-DATA-09 | depth/normal aux maps | `DataManager.cpp:616-660` | PNG/float files | arrays | 16-bit PNG depth; normals: pixel turn → bilinear → `turn_normal_vectors` | P3-F02 | `spirula-io` | 已完成 |
| C-DATA-10 | EXIF orientation | `DatasetCommon.cpp:45-70`, `ImageOrient.h` | JPEG EXIF | quarter turns | `none/orient/apply`; rotation applies to all aux maps | P3-F02 | `spirula-io` | 已完成 |
| C-DATA-11 | camera models | `core/CameraModel.h:21-26` | model + params | typed camera | PINHOLE/FISHEYE/EQUISOLID/EQUIRECTANGULAR | P3-F01 golden | `spirula-core` | 已完成 |
| C-DATA-12 | distortion tiers | `core/CameraModel.h:28-50` | coefficients | tier + 8-wide row | slot order per tier; zero extension; cheapest exact tier | P3-F01 golden | `spirula-core` | 已完成 |
| C-DATA-13 | unrepresentable lens fitting | `data/DistortionFit.h`, `data/SourceCamera.h` | source params | fitted tier + redistort | fit never rejects a dataset; exact below 0.1 px is left alone | P3-F01 numeric fixture | `spirula-core` | 已完成 |
| C-DATA-14 | projection/coordinate conventions | `data/CameraMath.h:1-42`, `core/CameraDistortion.cuh` | camera + point | pixel/ray | OpenGL c2w, CV +Z rays, normalized image coords | P3-F01 fixture numbers | `spirula-core` | 已完成 |
| C-DATA-15 | scene transform serialization | `data/SceneTransform.cpp:244-331` | centering + similarity | `scene_transform.json` | all matrix/quaternion/Euler spellings; georeference block | `fixtures/scene` + P3-F05 | `spirula-core`/`spirula-io` | 已完成 |
| C-DATA-16 | scene-center modes | `data/SceneCenter.h`, `DatasetCommon.cpp:523-545` | camera/point statistics | translation | `none/point-median/camera-median/camera-focus/point-mean/camera-mean`, `auto` resolves | P3-F05 unit tests | `spirula-core` | 已完成 |
| C-DATA-17 | seed point cloud PLY | `NerfstudioParser.cpp:235-276` | PLY | points + RGB | requires x/y/z + RGB, ascii/BE; double coordinates | `fixtures/splats/points.ply` + P3-F05 | `spirula-io` | 未开始 |
| C-DATA-18 | splat PLY read/write | `checkpoint/SplatPly.cpp` | PLY | splat scene | property order/raw meaning; ASCII read, binary LE write | `fixtures/splats/tiny_splat.ply` + P3-F06 | `spirula-io` | 已完成 |
| C-DATA-19 | checkpoint read | `engine/EngineCheckpoint.cpp`, `core/CheckpointIO.h` | `state.tar` + `.npy` | state blocks | ustar + NPY v1-v3; `state.json` fields and `format_version` 1 | `fixtures/checkpoints` + P3-F07 | `spirula-io` | 已完成 |
| C-DATA-20 | checkpoint write | `EngineCheckpoint.cpp:354-390` | state blocks | `step-%09d.ckpt` | same layout; rewrite adds atomic replacement and completion marker | P5-F05 single-file atomic snapshot with plan/Adam/sampler binding; generation and new-process resume pending | `spirula-train`/`spirula-io` | 进行中 |
| C-DATA-21 | resume prerequisites | `checkpoint/Resume.cpp:78-140` | run dir/checkpoint | config + step | classify model-only/full resume; full state/dataset/plan required; retain scene_center legacy rule | P3-F07/P5-F05 | `spirula-io` | 已完成 |
| C-DATA-22 | config read/write | `config/TrainConfig.h`, `config/TrainConfigJson.h` | flat JSON | typed config | flat flag keys, unknown ignored, missing defaults, no version today | P1-F02 + `fixtures/config` | `spirula-core` | 已完成 |
| C-DATA-23 | atomic persistence | `core/AtomicFile.h:15-23` | bytes | file replace | temp + rename; reference checkpoints are not atomic | P1-F05 (crash/corrupt tests) | `spirula-io` | 已完成 |
| C-DATA-24 | mesh export formats | `mesh/MeshExport.h` | mesh | PLY/OBJ/glTF/GLB/STL | format set and color modes; no overwrite of input | P7-F04 round trip | `spirula-io` | 未开始 |
| C-DATA-25 | bounded training batch loader | `data/DataManager.cpp`; Brush `brush-dataset/scene_loader.rs` as secondary design reference | images + sampling state | ordered batches/cache | no new runtime dependency; bounded decode/prefetch/cache bytes | P3-F08 `BoundedDatasetLoader` + `bounded_loader` tests; metrics and sampler JSON state; [prepared RGB8](../phase-5/prepared-dataset.md) verifies content before decoding the same buffer, with encoded/scratch reservation; [C09](../phase-5/c09-bounded-input-cache.md) verifies ordered B1 RGB8 lookahead, quiescent byte accounting and indexed preload failure | `spirula-io` | 已完成 |
| C-DATA-26 | edited splat view and chunked export | `checkpoint/SplatPly.cpp`; OOOSplat export view as secondary design reference | selection/transform + model | PLY chunks | preserve reference coordinates/raw attributes; explicit compression memory limits | P7-F07 independent readback | `spirula-io` | 未开始 |

## Rendering and GPU

| ID | capability | reference | input | output | compatibility assumption | verification (target) | owner | state |
|---|---|---|---|---|---|---|---|---|
| C-REN-01 | scene/primitive representation | `primitives/Primitive.cuh`, `engine/Engine.h` | splats | device arrays | means/quats wxyz/log scales/logit opacity/DC/SH | [P4-F03](../phase-4/projection-tiles.md) merged `4bfe999`: 64-byte legacy SH0 splats; [native f32 model consumer](../phase-5/native-color-rendering.md) executes CPU/GPU SH0–4/SB0–8 with raw WXYZ storage; [projection correction](../phase-5/projection-normalization.md) normalizes before covariance and includes stored-WXYZ VJP; other primitives/quantization remain unsupported | `spirula-render` | 进行中 |
| C-REN-02 | camera parameter binding | `engine/Engine.h:75-84` | camera + view matrices | GPU uniforms | intrinsics fx/fy/cx/cy; value-parameterized model/tier | [P4-F03](../phase-4/projection-tiles.md) real view/intrinsics GPU header, undistorted pinhole parity; other camera tiers remain unsupported | `spirula-render` | 进行中 |
| C-REN-03 | projection forward | `kernels/projection/*`, `EngineForward.cpp:160-330` | camera + splats | screen splats | 3dgs/mip/3dgut; packed/unpacked | [P4-F03](../phase-4/projection-tiles.md): merged `4bfe999`, verify 8/8: real CPU/GPU/C++ 3dgs SH0 undistorted pinhole fixture parity; mip/3dgut/packed variants unsupported | `spirula-render` | 进行中 |
| C-REN-04 | tile intersection and binning | `kernels/tile/IntersectTile.cu:420-580` | screen splats | (tile, splat) counts | 8x8 tiles, macro tile 8-128, int32 coarsening | [P4-F03](../phase-4/projection-tiles.md): merged `4bfe999`, verify 8/8: source-major AABB counts/scan/emission, overflow + 487500-pair pressure; ellipse rejection/coarsening unsupported | `spirula-render` | 进行中 |
| C-REN-05 | depth-key sort | `IntersectTile.cu:517-548` | tile/splat pairs | sorted pairs + offsets | `(tile_id << 32) \| depth`, deterministic ordering | [P4-F04](../phase-4/sort-raster.md), tip `de76f79`, merge `e415f9e`, GPU verify 8/8: real GPU 16×4-bit stable LSD + tile ranges; canonical f32 ties, empty/non-64/duplicates/full-exponent ordering and 487500-pair GPU-chain parity | `spirula-render` | 已完成 |
| C-REN-06 | rasterize and composite | `kernels/raster/RasterizationEval3DFwd_kernel.cuh:234-325` | sorted pairs | RGB, T, depth | front-to-back, early-out 1e-4, ray depth | [P4-F04](../phase-4/sort-raster.md) + [P4-F05](../phase-4/compositing-depth.md), tip `74c537e`, merge `9ea81be`, GPU verify 8/8: admitted 3dgs/SH0/undistorted/linear-RGB real WGSL FTB, configurable strict early-out, explicit GPU clear; 10 independent + 7 focused tests, 487500-pair parity; ledger peak 46448480 B / bound 46452544 B; unsupported primitives/appearance remain explicit | `spirula-render` | 已完成 |
| C-REN-07 | depth and median depth | `RasterizationEval3DFwd_kernel.cuh:262-322` | sorted pairs | depth buffers | expected ray depth; median via log-space 1/2 crossing | [P4-F05](../phase-4/compositing-depth.md), merge `9ea81be`, GPU verify 8/8: admitted ray expected=`Σvis·z/max(1-T,1e-10)` and strict half-T median before early-out; virtual z0, tiny nonzero-depth/T=1 and median=2/T=1 analytic goldens; distortion log-depth not admitted | `spirula-render` | 已完成 |
| C-REN-08 | appearance chain | `EngineForward.cpp:478-489` | rendered RGB | final RGB | background, PPISP, color space, bilateral grid in fixed order | [C02](../phase-5/c02-gpu-appearance.md) GPU forward, [C03](../phase-5/c03-gpu-appearance-vjp.md) device replay/VJP, and [C04](../phase-5/c04-q1-device-chain.md) resident Q1 loss/update integration passed review. | `spirula-train`/`spirula-render` | 已完成 |
| C-REN-13 | batch recording contract | `VulkanRuntime.cpp:267-339` | admitted resident buffers | submitted tile emission | owner scope, capacity, family/version/layout, context/generation, completion | [C05](../phase-5/c05-recording-contract.md) approved recording scope and rejection matrix. [C06](../phase-5/c06-batched-step.md) extends the scope to batched projection and verifies recovery with pending uploads and retained submissions. [C08](../phase-5/c08-gpu-memory-lifetimes.md) verifies rounded allocation capacity at the one-byte recording budget boundary. | `spirula-gpu`/`spirula-render` | 已完成 |
| C-REN-09 | readback and preview | `EngineQuery.cpp:33-118`, `TrainerCore.cpp:1977`, `Screenshot.cpp:378` | GPU buffers + versioned request | opaque RGB8 PNG | linear clamp+lround; tight top-left RGB; Constant bg only; atomic rename wins late Stop/SIGINT | P4-F06 [contract](../phase-4/preview-output.md); CPU/analytic full golden, CLI, cancel/retry, retained cleanup, 800×600 stage/copy costs, clean-ref isolated package; verify8/8 | `spirula-render`/`spirula-io`/application/CLI | 已完成 |
| C-REN-10 | CPU reference renderer | (new; reference parity tools) | scene + camera | projected scene records + raster coverage + composite image | CPU f64 scene/camera/tile/conic/composite reference | [P4-F01–F05](../phase-4/compositing-depth.md), merge `9ea81be`, GPU verify 8/8: complete admitted 3dgs/SH0/undistorted linear-RGB CPU f64 forward oracle vs 12-row independent TSV, full small-image goldens and 487500-pair GPU chain; no claim for unsupported primitive/camera modes | `spirula-render` | 已完成 |
| C-REN-11 | training forward saved state | `engine/EngineForward.cpp`, `kernels/raster/*` | scene/camera | float image + indexed intermediates | explicit saved/recomputed layout, lifetime and budget | [P4-F07](../phase-4/training-forward.md) CPU/GPU saved forward parity, request identity, Save/Recompute and preflight/release tests | `spirula-render` | 已完成 |
| C-REN-12 | raster/compositing VJP | `kernels/raster/*`, `engine/EngineLoss.cpp` | image gradient + forward state | projected gradients | production thresholds recorded; smooth numerical probes separate | [P4-F08](../phase-4/raster-vjp.md) CPU VJP: 30 projected-parameter finite differences; [P4-F10](../phase-4/gradient-aggregation.md) GPU raster/parameter chain, hard thresholds, normalized depth, budgets and recovery; required-GPU verify 8/8 | `spirula-render` | 已完成 |
| C-REN-13 | projection/covariance/SH VJP | `kernels/projection/*`, `engine/EngineForward.cpp` | projected gradients + parameters | 3D/quat/scale/SH/opacity gradients | parameterization and viewdir-to-mean chain explicit | [P4-F09](../phase-4/projection-vjp.md) CPU/GPU parameter-wise full-forward FD, clamp/saturation/invalid inputs and allocation/recovery tests; tip `8cde820`, required-GPU verify 8/8; [native SH/SB/raw-WXYZ chain](../phase-5/native-color-rendering.md) adds full-capacity color and viewdir-to-mean gradients, component oracle and 134-parameter CPU/GPU FD; [native projection oracle](../phase-5/projection-normalization.md) corrects the previous raw-rotation branch with original Vulkan forward/backward | `spirula-render` | 已完成 |
| C-REN-14 | gradient aggregation/refinement stats | reference backward families; Brush `brush-render/bwd` as secondary design reference | tile/visible gradients | full gradients + stats | capability-aware CAS/reduction, finite values and mapped indices | [P4-F10](../phase-4/gradient-aggregation.md) u32 CAS full-source GPU raster+parameter VJP, refinement oracle, GPU FD, pressure/variation and recovery tests; focused 6/6, required-GPU verify 8/8 (96.7 s) | `spirula-render`/`spirula-gpu` | 已完成 |
| C-GPU-01 | adapter selection and limits | `backend/api/BackendRuntime.h`, `backend/vulkan/VulkanContext.h:44-46` | requested features | adapter + capabilities | score discrete > integrated > other, VRAM tie-break when known; wgpu VRAM/uuid unavailable honest; required floors preserved in ResolvedLimits | P2-F01 headless | `spirula-gpu` | 已完成 |
| C-GPU-02 | device/queue lifecycle | `backend/vulkan/VulkanContext.cpp`, `EngineState.cpp` | process | context | session-owned GpuContext (no global singleton); reset_scene≠close; lost latch→owner poll/reopen; app SessionState not updated from GPU | P2-F02 host+synthetic lifecycle | `spirula-gpu` | 已完成 |
| C-GPU-03 | buffer/texture/readback | `backend/api/BackendRuntime.h:1-140` | bytes/images | GPU + back | staging+explicit wait; RGBA8 pitch; accounted scoped bytes (not VRAM); labels; pending/inflight hold; ticket RAII; submission reap | P2-F03 host+synthetic round trip / diagnose --resources; [C08](../phase-5/c08-gpu-memory-lifetimes.md) verifies bounded training leases, idle accounting, submission completion and readback release | `spirula-gpu` | 已完成 |
| C-GPU-04 | shader pipeline contract | `backend/vulkan/VulkanPipelines.*` | WGSL/shader entry | pipeline | stable key (name+version+entry+spec+bind_layout_version); affine v1/v2 same-ABI epochs; SP-GPU-005 path=`shaders/<name>.wgsl`; diagnose `--compute` | P2-F04 | `spirula-gpu` | 已完成 |
| C-GPU-05 | GPU errors and device loss | `VulkanContext.cpp:694-742`, `TrainerCore.cpp:1633-1636` | submit/wait | typed error + GPU-local diagnostics | error scopes→SP-GPU-001..005; Lost+reject; bounded ring; upload/readback/map metadata; post-submit waitable handle + latched wait Err; real OOM unsupported; no app session; stall watchdog deferred | P2-F05; [C09](../phase-5/c09-bounded-input-cache.md) verifies target-cache release on a lost Metal context and old-generation optimizer rejection after reopen | `spirula-gpu` | 已完成 |
| C-GPU-06 | headless smoke test | `backend/vulkan/tests/vk_*` | device | pass/fail/skip/unsupported | affine compute smoke (reuse F04/F05) + Fail reclaim; honest surface unsupported gate (present not verified); device/backend/features/limits + cleanup current0; packaging P2-F07 | P2-F06 | `spirula-gpu` | 已完成 |
| C-GPU-07 | window surface present | reference viewer/window swapchain path (behavior input only) | configured surface + frame | presented + visible frame | `Surface::get_capabilities(&adapter)` + format/present-mode negotiation; `CurrentSurfaceTexture` policy; Layer A pixel check ≠ Layer B `Queue::present` ≠ Layer C real-window visibility or supported compositor feedback (limits documented); readback alone cannot close; surface vs device loss distinct; software paint never counts as present | P2-F08 | `spirula-gpu` | 未开始 |

## Training

| ID | capability | reference | input | output | compatibility assumption | verification (target) | owner | state |
|---|---|---|---|---|---|---|---|---|
| C-TRN-01 | training worker and scheduling | `TrainerCore.cpp:1227-1893` | config + dataset | scheduled batches + progress (checkpoint later) | single application owner; scheduler commits batch cursor only after step success | P1-F07 owner + [P5-F01](../phase-5/training-worker.md) batch/epoch/retry/cancel/backpressure and GPU-forward diagnostic, owner late-run regression; full verify 8/8 | `spirula-train` | 已完成 |
| C-TRN-02 | per-pixel loss | `EngineLoss.cpp:929-963` | render + GT | RGB L2 + pixel VJP (alpha/depth weights) | unsupported loss families remain explicit | [P5-F02](../phase-5/spirula-3dgs-parity-plan.md) S06–S07: [basic RGB/YUV](../phase-5/native-rgb-loss.md); [one-scale SSIM plain+blur-tolerant](../phase-5/native-ssim.md); [default L1+.2 owner](../phase-5/native-default-loss.md) with plan.config identity + 135 auto-scale cases; [native multiscale](../phase-5/native-multiscale.md) CPU/WGSL pyramid + native VJP fold; [restricted raw score-map](../phase-5/native-score-map.md) plain+BT dual-map / BT λ0 blur / owner publish; [raster score consumption](../phase-5/native-raster-score.md) same 1/255 cutoff + original 8×8 f32 partials / one-hot original API acceptance proof / direct CPU+Metal-to-original abs≤2e-5; [step-bound raw raster](../phase-5/native-owner-score-binding.md) pre-update model/frame/step identity + transactional publication + old/new retention; homogeneous split-batch LossFull Max/Sum/Avg DeviceF32 fold + map_source_frame; conditioning/refinement/SCIELAB/FLIP/resident pending | `spirula-train` | 进行中 |
| C-TRN-03 | optimizer | `EngineOptim.cpp:667,768`, `TrainerCore.cpp:182-192` | gradients | updated state | Adam beta/eps, scheduled LR + warmup, fused path optional | [P5-F02](../phase-5/spirula-3dgs-parity-plan.md) S08–S11: host Adam chain exists; [native fp32 oracle](../phase-5/native-optimizer-oracle.md) pins 17 kernel cases and Apple SAM/score post-scale read timing; [native view radii](../phase-5/native-view-radius.md) provide CPU/GPU full-capacity projection statistics for later SAM/screen use; [native FP32 update candidate](../phase-5/native-fp32-update.md) has CPU/GPU update/regularizers/trust/full-color moments and short/100-update endpoints, with explicit live-device pow inputs for CPU Metal trajectory checks; host-only step-29 divergence remains recorded; [native step schedule](../phase-5/native-step-schedule.md) resolves scalar LR/reg/eps/activeSH from effective TrainConfig and drives real GPU updates while rejecting default quantized/fused; [native step counters](../phase-5/native-step-counters.md) add transactional full-capacity pre-step ages with lifecycle schedule admit; [native owner regularizer audit](../phase-5/native-model-owner-step.md) covers effective regularizer config and B1/B2 max-radius consumption on real Metal; [heterogeneous uniform owner](../phase-5/native-heterogeneous-batch.md) consumes full/tail packed steps with one native update and complete source IDs; default worker schedule pending; [isotropic update audit](../phase-5/isotropic-update-evidence.md) keeps composed-update/resume gates open | `spirula-train` | 进行中 |
| C-TRN-04 | densification/pruning | `EngineConfig.h:209-290`, `EngineDensify.cpp:156` | step + stats | grown/pruned set | schedules, caps, opacity floor, relocation | [P5-F03](../phase-5/spirula-3dgs-parity-plan.md) S12–S15: [C07](../phase-5/c07-resident-refinement.md) verifies resident scoring, donor selection, long-axis relocation/growth and MCMC noise on the admitted Q1 path. Broader ROI and strategy coverage remain open | `spirula-train` | 进行中 |
| C-TRN-05 | evaluation and metrics | `TrainerCore.cpp:1994-2349`, `EvalMetrics.h/.cpp` | eval split | `metrics.json` | pre-quantization float, mean per-image PSNR; reflect/full-map SSIM; cc_* separate | [P5-F04/P5-F07](../phase-5/spirula-3dgs-parity-plan.md#71-正式评估口径已核对的固定行为) S16.1 [formal float evaluator](../phase-5/native-eval-metrics.md) caller-supplied `NativeEvalMetrics` (native f32 returns, double mean→f32; original numeric oracle + cancel/fallible identity preflight; no held-out renderer/sampler/model/RNG/loss ownership); paired Truck/bicycle/room quality/time gate and SSIM/cc_* remain pending; [committed-model fixed-view](../phase-5/native-fixed-view-eval.md) prepared held-out index/fullSH/read-only CPU+GPU render and native PSNR; restricted explicit color/no appearance; full eval pending; [application/CLI endpoint](../phase-5/native-endpoint-eval.md) explicit held-out index, same committed owner/source identity and failure-before-Finished | `spirula-train` | 进行中 |
| C-TRN-06 | progress events | `TrainerCore.h:178-186,219-227` | step | typed event | step/latency/splats/metrics, called outside engine lock | P5-F04/P6-F01; [opt-in app bridge](../phase-6/native-owner-session-bridge.md) emits Started/StepCommitted(frame/epoch/cursor/loss/splats/active_sh/elapsed)/terminal after owner commit only; [session CommandPayload adapter](../phase-6/native-owner-session-cmd.md) maps to `Event::NativeOwnerStarted`/`NativeOwnerStep` + one `Completed` (no PSNR/checkpoint claim; P6-F01 still open) | `spirula-train`/`spirula-application` | 进行中 |
| C-TRN-07 | stop/pause/save-on-stop | `TrainerCore.h:270-280`, `TrainerCore.cpp:1764-1893` | command | final checkpoint | cooperative stop at step boundary, 130 on SIGINT | P5-F06 cancellation tests | `spirula-train` | 未开始 |
| C-TRN-08 | divergence detection | `TrainerCore.cpp:1644-1660` | loss/latency | warning event | non-finite or `rgb_loss > 1e3` logged once | P5-F06 | `spirula-train` | 未开始 |
| C-TRN-09 | validated executable TrainPlan | (new; reference config compatibility retained) | legacy config + dataset/GPU capabilities | resolved plan + digest | config admission is not execution support | P5-F08 original contract complete; [S01 config oracle](../../tools/strategy-golden/README.md) covers 16 × 251 effective fields and explicit override repair; [remaining admission gaps](../phase-5/train-plan.md) include complete lifecycle memory and auxiliary/preprocessing identity; [production RGB8 identity](../phase-5/prepared-dataset.md) is bound and verified; [schema-1/2 preservation](../phase-5/train-plan-compatibility.md) retains historical payloads/checkpoint digests; [schema-5 step memory](../phase-5/owner-memory-admission.md) uses render owner bounds and separate per-buffer limits; default step consumes configured GPU RGB/YUV/L1/L2/SSIM and LR horizon; [native owner config binding](../phase-5/native-model-owner-step.md#s01完整有效配置绑定修复) rejects all 251 effective-field mismatches before initialization; [reference source gate](../phase-5/reference-source-identity.md) binds pin/root/local origin/index/raw bytes in verify and actual observer; [typed oracle manifest](../phase-5/typed-oracle-manifest.md) binds five quality defaults, 20 seed records, 27 uniquely ordered step records, typed tensors, raw Infinity semantics and bounded hash/path reads; [common reference admission guards](../phase-5/reference-config-admission.md) add production-object branch probes and new-plan/worker/native-owner execution checks while preserving historical decoding; [session resolution admission](../phase-5/reference-session-resolution.md) adds 91 production session probes and enabled-only schedule guards with historical payload preservation; [typed host source ledger](../phase-5/reference-field-ledger.md) binds all 251 declarations, 2,337 typed references, 155 control spans and reviewed Rust source reads, with runtime/backend coverage explicitly open; [fresh CMake receipts](../phase-5/reference-build-identity.md) bind an initial production CLI/host observer profile; [bounded host capture](../phase-5/safe-oracle-capture.md) adds pre/post admission and no-replace publication; healthy tensor/RNG/replay and schedule/resident strategy remain open | `spirula-train`/`spirula-application` | 已完成 |
| C-TRN-10 | reference splat initialization | `src/app/TrainerCore.cpp:230-425`, `src/data/RandomPoints.cpp` | points/cameras/config/RNG/PLY | initial model + RNG state | effective defaults, exact KNN meaning, cap/min-count/jitter/DC/opacity/rotation | [P5-F02 S03](../phase-5/spirula-3dgs-parity-plan.md): [seed numeric implementation](../phase-5/seed-initialization.md) has 20 pinned cases; [native model owner](../phase-5/initialized-model.md) preserves f32/WXYZ/SH/SB/capacity; [seed color conversion](../phase-5/seed-color-conversion.md) covers 3,600 native profile pairs and model v2 target color identity; [actual native render consumer](../phase-5/native-color-rendering.md) now reaches GPU pixels/full-color gradients; same-owner native FP32 update and re-render now pass; [production initialization observation](../phase-5/production-stage-oracle.md) preserves all raw model attributes with source4/valid4/capacity16; [FT2 actual owner initialization](../phase-5/ft2-initialization-schedule.md) compares all tensors/count/capacity/padding for 17 valid original seed cases with max absolute error 0, separates fixed initialization seed42 from loader seed17, and explicitly rejects two SH4 cases plus empty input; broader S03 options remain open | `spirula-train`/`spirula-io` | 进行中 |
| C-TRN-11 | reference sampling and schedules | `src/data/DataManager.cpp`, `src/engine/EngineDataManager.cpp`, `TrainerCore.cpp` | dataset/committed step/RNG | batches/slots/divisors/step config | uniform/deficit/group/progressive and exact trigger/reduction semantics | [P5-F02 S04](../phase-5/spirula-3dgs-parity-plan.md): bounded sampler exists; [native sampler trace](../phase-5/native-sampler-trace.md) records issue/complete/consume/commit with CPU issue-order + DISK ready-queue OOO fixtures (opt-in; default worker unchanged); [native step schedule](../phase-5/native-step-schedule.md) covers optim LR/reg/activeSH consumer; [native step counters](../phase-5/native-step-counters.md) cover per-splat age lifecycle admit; [native uniform B1 issue consumer](../phase-5/native-uniform-schedule.md) exact CPU/no-validation MT64/groups/multi-epoch and owner rollback; [homogeneous split-batch](../phase-5/native-split-batch.md) adds actual B2/B3/tail gradient and once-only lifecycle updates (host accumulation) plus LossFull Max/Sum/Avg DeviceF32 score fold with transactional owner publication / map_source_frame; live CPU+GPU 24-case original raw-lane/param/moments oracle in `tests/native_batch_score.rs`; [heterogeneous uniform admission](../phase-5/native-heterogeneous-batch.md) adds original full-chunk/tail packing, equal-length tie profile, actual CPU/GPU owner consumption and complete app source IDs; [render-floor batch policy](../phase-5/native-render-batch-policy.md) consumes original frustum quantile + cap branch in owner and transcript budgets; [FT2 composed default schedule](../phase-5/ft2-initialization-schedule.md) binds LR/SH/refinement/noise predicates to committed owner steps, checks 14 actual C++ refinement boundaries, accepts inactive default budget with actual allocation cap, and verifies real-GPU Truck SH0→1→2→3; conditioned/learned maps, DISK/deficit/active progressive/session sampler and growth/noise execution remain pending; [production seed observation](../phase-5/production-stage-oracle.md) binds actual CPU/B1 frame slots for seed42 repeat and seed7; [production sampler poststate](../phase-5/production-rng-state.md) matches 312-word MT continuation, group/epoch schedule and cursor at 36 real CPU/B1 boundaries with 22,464 exact outputs; wider RNG and DISK coverage remain open | `spirula-train`/`spirula-io` | 进行中 |
| C-TRN-12 | GPU-resident training update | `src/engine/EngineTrainStep.cpp`, `EngineOptim.cpp` | device forward/loss/gradients/state | committed device model | narrow validated kernels, no implicit host optimizer substitute | [P5-F02 S09](../phase-5/spirula-3dgs-parity-plan.md): [native FP32 GPU update](../phase-5/native-fp32-update.md) staged upload/readback; [native model-owner step](../phase-5/native-model-owner-step.md) binds prepared frame→forward/RGB/backward/lifecycle (default worker unchanged); [native resident optimizer loop](../phase-5/native-resident-loop.md) keeps packed params/moments/counters in validated GPU ping-pong buffers with explicit snapshot/restore and post-write failure semantics; [FT1 configured native route](../phase-5/ft1-input-split.md) uses real adapter capabilities and managed stage budgets, with 48 original-size Truck commits under unchanged 512 MiB host/device caps; forward/loss/VJP residency and default worker remain open; [app session bridge](../phase-6/native-owner-session-bridge.md) runs bounded owner steps via AD-P6-F07-01; [production stage observation](../phase-5/production-stage-oracle.md) stores original forward/backward/update/moments and two growths; Rust trajectory replay remains open | `spirula-train`/`spirula-render`/`spirula-gpu`/`spirula-application` | 进行中 |
| C-TRN-13 | appearance training state | `EngineColorSpace.cpp`, `EngineBilagrid.cpp`, `EnginePpisp.cpp`, `TrainerCore.cpp` | photo slots/color config/EXIF | trained background/grid/PPISP + gradients | full init/forward/backward/optim/eval/resume chain | [P5-F02 S10](../phase-5/spirula-3dgs-parity-plan.md); rendering facet C-REN-08; [reference appearance checkpoint observation](../phase-5/production-stage-oracle.md) retains all grid/PPISP parameters and accumulators with finite checks and raw repeat differences; Rust implementation remains unstarted | `spirula-train`/`spirula-render` | 未开始 |
| C-TRN-14 | quantized/fused optimizer variants | `backend/vulkan/shaders/optim_quant.slang`, `optim_geometry.slang`, `optimizer.slang`, `TrainerCore.cpp:622-627`, `EngineTrainStep.cpp:106-111`, `core/PixelFormat.h`, `rgb_format.slang` | state/gradients/layout/plan/images | updated encoded state / packed RGB | reference rounding, block bounds, counters and relocation copy/reset semantics; image_bits=16 pair layout | [P5-F02 S11 / P5-F03 S13](../phase-5/spirula-3dgs-parity-plan.md): [FP16 image storage boundary](../phase-5/native-image16.md); [FT6 fused accept/report](../phase-5/ft6-quantization-fused.md) + [level-1 packed storage](../phase-5/native-quantization-storage.md) with growth-disabled q1 physical rows = initialized actives (logical `cap_max` unchanged; Truck 136029 under 512 MiB setup); [C07 Q1 migration](../phase-5/c07-resident-refinement.md) verifies two expansions and same-capacity relocation against an independent CPU reference. Broader quantized/fused coverage remains open | `spirula-train`/`spirula-gpu` | 进行中 |

C-TRN-01/12/14 的 [C06 整步批量编码](../phase-5/c06-batched-step.md)覆盖
常驻 Q1 投影、排序、反向及统一回读校验后的原子发布。Truck 固定输入和
故障回滚经 Elon #451 复审通过，常驻步为 2 次提交、2 次等待和 2 次映射。
[C07](../phase-5/c07-resident-refinement.md)在同一事务中发布设备模型、Q1 与评分状态，
覆盖设备评分回滚及增长后继续常驻。Truck 三次增长的整模回退为零。
[C08](../phase-5/c08-gpu-memory-lifetimes.md)为 C-TRN-12/14 验证新旧常驻容量与迁移缓冲共存。
Metal Truck 固定拓扑暖步零分配，三次增长后的普通步最大单笔小于 1 MiB。
[C09](../phase-5/c09-bounded-input-cache.md)为 C-TRN-01/02/11/12 验证 B1 发放顺序与
RNG、四槽 RGB8 目标缓存、60 种颜色配置的 `1e-6` 容差及设备失效后的重建。Truck 普通步
上传减少 74.13%，耗时与读回差距见验收记录。
[C10](../phase-5/c10-fusion.md)为 C-TRN-03/04/12/14 验证单视图 Q1 诊断融合。
257 行固定梯度、更新和编码逐字节一致。实际派发按步记录，增长评分读取旧参数时回退
到 split。默认仍为 split，完整 C++ FPBO 布局和长程等价性尚未验收。
[C11](../phase-5/c11-kernels.md)已完成 C-REN-05/12 与 C-TRN-12/13 的 Metal 专项复核。
稳定排序、光栅 VJP、三参数校验及四项计数通过。网格反向默认 64 线程，8×8 和 16×16
显式启用。普通步 56.35 ms，未达 50 ms，整程等价性待 T07 验收。
[C12](../phase-5/c12-path.md)补充 C-TRN-12/14 的默认入口逐步证据。
[C13](../phase-5/c13-default-medium.md)已在满足准入的默认 medium Q1 热步启用 GPU 外观、Loss/SSIM 和 VJP，
冷步及不支持的组合记录回退。模型更新实际为 split。热步上传 1,678,896 B、回读 73,916 B，提交、等待、映射各 2 次。
[C14](../phase-5/c14-appearance.md)第五轮在合批路径用设备双槽更新 PPISP 和双边网格。
逐相机梯度、曝光除法中点、正则近抵消、高曝光、次正规均值与累积、
颜色矩阵、网格微小邻差及整格 TV 溢出、共同发布、失败取消和保存后再入
均经 Metal 验证并已验收。
默认第 201 步上传 1,605,244 B、回读 152 B（含评分），普通对照回读 148 B。外观梯度回读 0 B，
提交、等待、映射各 2 次。冷启动报告梯度回读。按曝光匹配随机背景时，Q1 在首个事件前拒绝，
Q0 非线性 Rec.709 sRGB 报告 `appearance_update:host_optimizer`，显式设备 VJP Save 报 `SP-INP-004`。
全链常驻标志为 false，T07 整程训练暂停。

[C15](../phase-5/c15-residency.md)补充 C-REN-13 和 C-TRN-04/12/14 的发射、排序与跨代预算证据。
4 GiB 下初始与百万活跃行的默认外观 Q1 普通、默认噪声热步均逐步验证 GPU 派发、
外观梯度零回读和 2/2/2，同步覆盖重定位、缓存驱逐和保存再入。百万行扩容在 4 GiB 和
6,027 MiB 分别因两代共存和迁移工作区不足于首次更新前拒绝，8 GiB 另验两次增长。
纯重定位在 4 GiB 完成一次 28 B 校验后拒绝，同一 worker 提额重试成功。
满容量零噪声下，无死行和可证明全死两组均在 4 GiB 完成六步及保存。全死仍计费抽样，
加默认噪声在 6,005 MiB 重绑，有追加空间则独立核算两代与迁移。零门槛且无过期的连续细化
在 6,005 MiB 六步保存。共享额度组在 6,100 MiB 第 3 步保守拒绝。复用缓冲按租约清零一次。
跨提交配对按互异死行与供体的数量上界核算。满百万行独立 1 和共享 0.75 两组
均从 6,011 MiB 起通过。全新 CLI 的纯最大权重门槛 1 在 4 GiB 通过两次全死抽样、
复位和六步保存。长半衰期下按打包峰值、设备来源和已提交历史预检，覆盖保存后再入
即细化、零配对重绑和真实分裂后撤销权重上界。无历史时按冷步 before 的实际 logit
估算设备 sigmoid 上界。满百万行、门槛 0.999、半衰期 20,000 时在 4 GiB 六步保存。
第九轮按实际设备误差和 FP32 格点估算 sigmoid 与分段光栅。基于本代 Adam 矩、
步龄与学习率给出有限窗口的位移界。负端两邻、旧 64 与新增 5 个位型、固定透明度
和三种判据的短窗在 4 GiB 均完成六步保存。高初值组在 4 GiB 写前拒绝，8 GiB
真实重定位两次。第十轮按步龄核 Adam 偏差校正和额外量化，区分权重种子、实际光栅与正分，
分别预检抽样和配对。默认率三判据与不可见输入在 4 GiB、单活行在 6,005 MiB 六步保存。
第十一轮以实际冷包、历史权重和配对新值更新供体上界，按裁剪与量化顺序外推噪声后的存活界。
第十轮独审九例均在原预算六步保存，20,035 个高值行在 6,005 MiB 写前拒绝。
第十一轮原版按 e851 复判通过。

[C16.01](../phase-5/c16-01-candidate.md)登记正式入口两端程序与配置、原尺寸 Truck 255 个文件
及 interval-8 有序划分的外部准入检查。受控启动在创建目录前按物理祖先排除输出重叠，
检查辅助对象和逐文件摘要。运行期间须独占现场。C-TRN-12/14 的逐步执行证据与整程验收仍待后续任务核销。

C-TRN-12/14 的 [T01 Q1 常驻准入](../phase-5/t01-q1-resident-admission.md)覆盖
配置化入口的常驻与 staged 对照、预算拒绝和默认噪声调度回退。完整训练轨迹按 FT8 验收。
[T02](../phase-5/t02-q1-resident-schedule.md)覆盖裁剪后的常驻 revised MCMC
噪声、含噪增长的 staged 提交和下一步重新准入。
[T03](../phase-5/t03-q1-growth-and-host-memory.md)覆盖跨量化块增长、设备发布
回滚和主机 FP32 镜像按需物化，并记录百万活跃高斯的分步内存与传输。
[T04](../phase-5/t04-q0-device-score-sync.md)覆盖 Q0 设备评分、反向
校验合并，以及保留主机评分消费者的回归。
[T05](../phase-5/t05-q0-raster-backward.md)补录 8/16 px 光栅反向梯度、
同深度顺序和评分回归，按整步正反序结果保留原实现。

[T06 unsafe 审计](../phase-1/t06-unsafe-audit.md)为 C-DATA-23 的 Windows
原子发布和 CLI 信号、输出测试记录平台边界，并为例外增加 policy 负例。

C-TRN-09 的 [FT1 准入证据](../phase-5/ft1-input-split.md)补齐受限正式原生入口的
配置读取/展开、COLMAP/prepare、plan 输出/完整性检查、loader 与步内阶段的
受管 typed payload；保留历史 schema、canonical 字节和 digest。真实设备能力
替代 formal 路径的测试能力，百万容量在 GPU/模型前以分项字节拒绝。
该证据不扩展 P5-F08 原完成范围：appearance、增长、量化、保存、默认 medium
和全进程/RSS 仍需后续各 owner 验收，完整策略 S01.3 保持开放。

C-TRN-09/12 与 C-CLI-03 的 [FT2 默认调度证据](../phase-5/ft2-initialization-schedule.md)
补充正式入口保留 inactive budget=true、实际容量 cap、SH3 的 48 帧真实 GPU
提交与失败重试；旧 false 配方和 active resolution 分配前拒绝均通过 CLI 回归。
没有新增持久化调度载荷或改变历史 schema/digest；上述全局状态保持不变。

C-TRN-02/03/12 与 C-CLI-03 的 FT3 证据覆盖正式训练入口的 SH3、默认 RGB loss、
FP32 lifecycle 更新、原生 worker 步数约束和已提交状态，以及原尺寸 Truck 的 4 步与
48 步 C++/Rust 同覆写对照。留出 PSNR 来自同一个固定视角。参见
[FT3 训练与诊断](../phase-5/ft3-native-training-worker.md)。
FT1–FT3 的已验收代码已进入 `main`，合入记录见
[第一里程碑](../phase-5/first-training-milestone.md#5-验收记录)。

C-TRN-02/03/05 的 FT4 证据覆盖 FP32 PPISP 和 RGB bilateral grid 前向、VJP、
AdaGrad 与原生留出帧绕过。固定 C++ 记录和 Metal Truck 4/48 步对照通过。
正式训练已接通同尺寸深度和法线监督的 GT 网格、渲染深度梯度和 AdaGrad
更新。appearance GPU 常驻和默认量化路径仍开放。
参见 [RGB 验收](../phase-5/ft4-native-appearance.md) 和
[geometry 验收](../phase-5/ft4-geometry-appearance.md)。

## UI

| ID | capability | reference | input | output | compatibility assumption | verification (target) | owner | state |
|---|---|---|---|---|---|---|---|---|
| C-UI-01 | window and screen navigation | `gui/GuiApp.h:120`, `GuiApp.cpp:3329-3334` | commands | screens | Home/NewDataset/Train/Viewer/Batch/Mesh | P6-F03 Slint behavior test | `spirula-ui` | 未开始 |
| C-UI-02 | config editor and validation | `gui/ConfigUI.h`, `config/TrainConfig.h` | config table | edited config | tiers/basic/advanced/expert and translated labels | P5-F08/P6-F03 supported-capability checks | `spirula-ui` | 未开始 |
| C-UI-03 | dataset load and preview | `gui/GuiApp.cpp:8605-9271`, `EngineDataManager.cpp:581` | dataset path | preview | loads through application/session; no direct IO/GPU | P6-F04 | `spirula-ui` | 未开始 |
| C-UI-04 | training start/stop/resume | `gui/TrainRunner.cpp:124-149`, `GuiApp.cpp:11598-11606` | commands | status + metrics | same session as CLI; stop may save | P6-F05; [presentation probe](../phase-6/native-owner-ui-bridge.md) + [session submit view-model](../phase-6/native-owner-ui-session-model.md) (scalars only; no design screen / PSNR) | `spirula-ui` | 进行中 |
| C-UI-05 | log and error feedback | `gui/GuiApp.cpp:10696-10699`, `TrainRunner.cpp:160-180` | events | log panel/modal | raw error text plus typed code; retry on data errors | P6-F03/P6-F06 | `spirula-ui` | 未开始 |
| C-UI-06 | GUI automation surface | `gui/Automation.cpp:734-746` | HTTP/UI events | state/tree/screenshot | loopback, off by default | P6-F06 (optional) | `spirula-ui` | 未开始 |
| C-UI-07 | shared session with CLI | `GuiApp.cpp:1391-1410` | application API | same events | CLI and UI submit the same commands | P6-F06 parity test | `spirula-application` | 未开始 |
| C-UI-08 | measured Slint presentation path | (new; reference viewer blit is behavior input) | application image/opaque presentation | displayed frame | no public wgpu in UI; shared/readback fallback cost recorded | P6-F07 copies/latency/lifetime | `spirula-ui`/`spirula-application`/`spirula-gpu` | 已完成 |

## CLI and application

| ID | capability | reference | input | output | compatibility assumption | verification (target) | owner | state |
|---|---|---|---|---|---|---|---|---|
| C-CLI-01 | flat flag parsing | `cli/main.cpp:82-135,499-527` | argv | `TrainConfig` | flag names, `-`/`_` equal, bools take values | P6-F02 golden parse | `spirula-cli` | 未开始 |
| C-CLI-02 | presets | `config/TrainConfig.h:440-600` | preset name | config | 7 named presets + GUI preset files | P6-F02/P6-F03 | `spirula-core`/`spirula-cli` | 未开始 |
| C-CLI-03 | train command flow | `cli/main.cpp:468-642` | args | run + logs | load -> setup -> train -> eval; `--help`/`--help-all` | [FT1 formal `train`](../phase-5/ft1-input-split.md) without out/checkpoint/resume routes through application to configured native owner; config/steps/seed/eval overrides precede identity and plan; SetupAdmitted reports itemized budgets, 48 Truck commits pass and unsupported medium/over-budget capacity reject explicitly; early train/resume PNG path and [opt-in `train-native-owner`](../phase-6/native-owner-cli-adapter.md) retained; [explicit endpoint eval](../phase-5/native-endpoint-eval.md) remains diagnostic; full default-medium/eval/export/help alignment still later FT / P6-F02 / S21 | `spirula-cli` | 进行中 |
| C-CLI-04 | exit codes and error text | `cli/main.cpp:626-642`, `Main.cpp:266-273` | outcome | 0/1/2/130 | `error: <msg>` on stderr; usage 2; SIGINT 130 | P6-F02 | `spirula-cli` | 未开始 |
| C-CLI-05 | device selection flag | `cli/main.cpp:287-349` | index/name/uuid/auto | device | prints a table, warns on known-bad devices | P6-F02/P2-F01 | `spirula-cli`/`spirula-gpu` | 未开始 |
| C-CLI-06 | resume command | `cli/main.cpp:539-542`, `checkpoint/Resume.h` | run dir/checkpoint | resumed session | explicit flags override checkpoint config | P6-F02/P5-F05 | `spirula-cli` | 未开始 |
| C-CLI-07 | subcommands other than train | `Main.cpp:71-106`, `Tools.h:52-62` | argv | tool output | sfm/sam/mesh/geometry/dense/e57/lidar/partition/encode later | P8/P7 target features | `spirula-cli` | 未开始 |
| C-APP-01 | command/event session API | (new; reference is `TrainerSession` + GUI worker) | commands | events | one application owner, bounded history/snapshots, source seq gaps and resync | P1-F07 fake probe owner；[opt-in native owner bridge](../phase-6/native-owner-session-bridge.md) + [presentation/UI probe](../phase-6/native-owner-ui-bridge.md) + [`NativeOwnerStart`/`Stop`](../phase-6/native-owner-session-cmd.md) + [UI session model](../phase-6/native-owner-ui-session-model.md) (subscribe/poll/resync; no second SM); [integrity regressions](../phase-6/native-owner-session-integrity.md) cover ownership/drop-NEW/restart/drained teardown with required-GPU verify 8/8；完整业务集成仍属 P6-F01 | `spirula-application` | 进行中 |
| C-APP-02 | cancellation and progress | (new; reference atomics) | token | events | cooperative, idempotent cancel, defined terminal event | P1-F03/P1-F07/P1-F09/P5-F06/P6-F01；bridge cancel before start / at step boundary / during GPU construct maps to single Cancelled terminal；session `NativeOwnerStop`/`Stop` maps in-flight start to one Canceled; sticky pre-start cancel and Shutdown first-reason preservation have [integrity evidence](../phase-6/native-owner-session-integrity.md) | `spirula-core`/`spirula-application` | 进行中 |

## Cross-cutting

| ID | capability | reference | input | output | compatibility assumption | verification (target) | owner | state |
|---|---|---|---|---|---|---|---|---|
| C-X-01 | error taxonomy | `runtime_error` everywhere; CLI text | failure | typed error | stable codes, category, retryability, context | P1-F01 | `spirula-core` | 已完成 |
| C-X-02 | logging and diagnostics | `TrainerCore.cpp:775-779`, `Log.h` | events | text | stable message content for scripts | P6-F02/P9-F05 | `spirula-application` | 未开始 |
| C-X-03 | catalog versioning | none in reference config/checkpoint | file | version + migration | add versions; keep unversioned readers | P1-F02/P3-F07 | `spirula-core`/`spirula-io` | 进行中 |
| C-X-04 | performance baseline | `docs/testing.md` (reference) | workload | metrics | per-slice resource/time records, quality/convergence and resume | P1-F08 报告格式和 CPU 样本已完成。[C00](../phase-5/c00-step-baseline.md)归档默认 Truck、百万普通与噪声步骤及 Metal 提交时间线。[C01](../phase-5/c01-rgb-buffers.md)补齐同输入 RGB 投影分配、owner 前后向时间和三组 300 步诊断。P9 汇总待执行 | workspace | 进行中 |
| C-X-05 | cross-platform adapter coverage | CI matrix | platform | report | macOS/Linux/Windows records, skip reasons | P9-F01 | `spirula-gpu` | 未开始 |
| C-X-06 | minimal CLI package | (new) | clean checkout | isolated runnable package | `spirula-xtask package`/`check`/`run`: locked archive build, MANIFEST+NOTICE+allowlist, canonical `bin/<name>`, one-shot NOREPLACE rename; macOS tested (Metal smoke); Linux implemented untested; Windows publish unsupported; no signed installer (P9-F04); P4-F06 schema2 preview sample/full golden and clean-ref source-free run pass; schema1 reader retained; train sample later (P5-F07) | P2-F07/P4-F06/P5-F07 | `spirula-xtask` | 已完成 |
| C-X-07 | pinned tool/process management | reference auxiliary commands; OOOSplat engine/process policies as secondary reference | versioned runtime artifact/request | verified installation + validated output | existing stack rules remain; bounded logs, process-tree cancel and rollback | P8-F07 isolated tests + platform acceptance | `spirula-io`/`spirula-application` | 未开始 |

## Owners and phases summary

| owner crate | capability IDs | first target phase |
|---|---|---|
| `spirula-core` | C-DATA-11..16, C-DATA-22, C-CLI-02, C-APP-02, C-X-01, C-X-03 | P1-F01, P3-F01 |
| `spirula-io` | C-DATA-01..10, C-DATA-17..26, C-X-03, C-X-07 | P1-F05, P3-F02..F07 |
| `spirula-gpu` | C-GPU-01..07, C-REN-14, C-UI-08, C-CLI-05, C-X-05 | P2-F01..F06, P2-F08 |
| `spirula-render` | C-REN-01..14 | P4-F01..F10 |
| `spirula-train` | C-TRN-01..14 | P5-F08 validation first, P5-F01..F07 |
| `spirula-ui` | C-UI-01..06, C-UI-08 | P6-F07 early, P6-F03..F06 |
| `spirula-cli` | C-CLI-01..07 | P1-F09 early, P6-F02 |
| `spirula-application` | C-APP-01..02, C-TRN-09, C-UI-07..08, C-X-02, C-X-07 | P1-F07 early, P6-F01 |
| workspace/`spirula-xtask` | C-X-04, C-X-06 | P1-F08/P2-F07, P9-F02/P9-F04 |

## Gaps recorded by this matrix

- `C-X-01` is implemented in `spirula-core` (P1-F01): the 26-code catalog,
  categories, retryability, context keys, CLI text and exit codes. Other
  implementations and pending portions are recorded below.
- `C-DATA-22` is implemented in `spirula-core` (P1-F02): the 251-field
  config table, `schema_version` 1, and legacy reads. `C-X-03` remains
  `进行中` for the remaining versioned writers; P3-F07 validates checkpoint
  `format_version` on legacy reads.
- `C-APP-02` has the core token and progress/terminal payloads (P1-F03),
  application channels (P1-F07), and CLI SIGINT (P1-F09). Actual training
  checkpoints and complete UI integration remain P5-F06/P6-F01, so the row
  stays `进行中`.
- `C-DATA-11`..`C-DATA-14` are **已完成** under P3-F01 (code tip `37b7a73…`;
  READY `/tmp/spirula-p3-f01-review/REVIEW-37b7a73.md`; landed on main;
  [phase-3/camera.md](../phase-3/camera.md)): four models, three tiers with
  demote/promote, CameraMath (incl. `pixel_ray` / Jacobian / panorama),
  SourceCamera, DistortionFit Chebyshev+LM+Lawson+ladder+auto FOV with
  pin `9a24f099…` / `tools/camera-golden` holdouts,
  `fixtures/manifest.json` registration for
  `camera/cpp-golden/camera_math.json`, and active source `-1` vs original
  metadata. Orthographic remains explicitly unsupported
  (AD-P3-F01-01 / `SP-INP-004`). CPU host goldens stay authoritative vs later
  GPU tolerances. P1 pinhole API/goldens unchanged.
- `C-DATA-07` / `C-DATA-08` / `C-DATA-09` / `C-DATA-10` are **已完成** under
  P3-F02 ([phase-3/image-orient-mask.md](../phase-3/image-orient-mask.md))
  after main land (`6f2b79c…` / merge `da0ea36…`).
- `C-DATA-01` / `C-DATA-02` / `C-DATA-03` / `C-DATA-06` are **已完成** under
  P3-F03 ([phase-3/colmap.md](../phase-3/colmap.md); independent READY, merged
  to main as `a35823f`): text+LE binary COLMAP cameras/images/points3D (bin
  preferred; points optional); 18-model bake + P3-F01 fit; OpenGL c2w; recon
  probe + explicit path; train/eval/validation splits; admitted `LoadDataset` /
  CLI `load-dataset`. P3-F04 extended `C-DATA-01` detection.
- `C-DATA-04` / `C-DATA-05` are **已完成** under P3-F04
  ([phase-3/nerfstudio-metashape.md](../phase-3/nerfstudio-metashape.md);
  independent READY, merged to main as `947108e`): Nerfstudio `transforms.json`
  and Metashape XML. `.psx` zip loading stays typed unsupported.
- `C-DATA-18` / `C-DATA-19` / `C-DATA-21` are **已完成** under P3-F06 / P3-F07
  ([splat-format.md](../phase-3/splat-format.md),
  [checkpoint-metadata.md](../phase-3/checkpoint-metadata.md)); both merged to
  main. New-bundle reading and restore stay in P5-F05/P5-F07.
- `C-DATA-15` / `C-DATA-16` are **已完成** in P3-F05 (`spirula-core` center /
  region; `spirula-io` scene-transform / region JSON + dataset apply). The
  shared similarity path covers translation, rotation, and scale; arbitrary
  saved transforms remain explicit API calls. See
  [phase-3/scene-transform-region.md](../phase-3/scene-transform-region.md).
- `C-REN-01` has CPU splat checks for finite means, `wxyz` quaternions, log
  scales, and logit opacity (P1-F04). Device arrays and SH bands stay in
  P4-F01, and the PLY layout stays in P3-F06, so the row stays `进行中`.
- `C-DATA-23` is implemented in `spirula-io` (P1-F05): unique sibling temps,
  completeness checks, POSIX rename / Windows `MoveFileExW` replace, orphan
  recovery, and the temp harness. Config save/migration with `{path}.bak`
  finishes the P1-F02 filesystem contract. Checkpoint bundle schema and
  completion markers remain P5-F05; `C-DATA-20` is `进行中` with an early atomic schema1 snapshot.
- The workspace verify gate is implemented by `spirula-xtask` (P1-F06):
  inherited lints, architecture edges, declared feature combinations, and
  compile steps pinned to the rustc host via `--target`. That gate is not
  `C-X-06` (minimal CLI package; P2-F07 → `已完成`, owner `spirula-xtask`).
  Multi-platform matrices remain `C-X-05` / P9-F01.
- The reference's `config.json` and checkpoint have no validated version
  field. Config now adds `schema_version` and keeps an unversioned reader.
  Checkpoint validation is unchanged.
- The reference has no CPU reference renderer for every stage; `C-REN-10`
  records the work the rewrite must add, not a reference feature.
- Auxiliary pipelines (SfM, SAM, video, dense, mesh, partitioning) are listed as
  `C-CLI-07` only at their entry boundary; they get their own matrix rows
  when Phase 7/8 starts; C-X-07 now separately tracks their shared tool/process
  foundation, not completed SfM/video algorithms.

- The new saved-state/VJP/aggregation rows remain unimplemented; existing CPU
  math/config/atomic tests do not validate GPU training. Per-stage budgets and
  full-resume tests remain target gates in
  [development-gates.md](../development-gates.md). Initial CLI packages are
  `C-X-06` / P2-F07（已完成）. `C-UI-08` / P6-F07 tip recorded per-frame copy
  bytes and host produce→deliver latency (CUA window draw); process-wide CPU
  total peak was **not** measured; software rendering notifier may stay
  unverified (`Unsupported`) while CUA-visible software draw is recorded
  separately — still **not** wgpu surface present.

- `C-REN-09` is **已完成** under P4-F06 (code `b0b80452e0bac53ba252621050d71a148ca67ca1`,
  merge `234031884eac65ebaaa29f63c3b993cd5c0e536b`): independent render/IO/application/CLI/package
  review; GPU-required verify **8/8 (80.1 s)**; clean archived revision package
  preview and Metal smoke pass. `C-X-06` gains the schema2 sample while schema1
  remains readable. This does not close surface present, UI preview or training.


## 2026-11-01: full 3dgs training strategy target

[The implementation plan](../phase-5/spirula-3dgs-parity-plan.md) defines S00–S27,
the reference branch ledger and separate coverage/numerical/RNG/product gates.
These are pending requirements. Existing completed rows retain only their
explicit admitted scope; SH0/pinhole proofs do not establish higher-SH,
distorted-camera, full loss or training-strategy equivalence. P5-F02 remains
current in the main plan, and original P5-F01/P5-F08 acceptance is not silently
extended to all reference training fields.

The old benchmark binary reports `6b70e20`, while the pinned source is
`9a24f099`. Source checking alone is insufficient binary provenance. S00 must
rebuild the oracle and bind effective defaults, source/build/binary/data hashes
before generating new acceptance goldens. The earlier Truck diagnostic is not
a final parity gate. Each reachable optional branch needs execution evidence;
being default-off or explicitly rejected in Rust does not complete coverage.

The [commit-level task book](../phase-5/spirula-3dgs-execution-tasks.md) specifies
implementation seams and acceptance per slice. C-TRN-10 must preserve exact
selected-row KNN/repeat semantics and the reference's actual uniform-color
predicate. C-TRN-11 must control and record the production sampler RNG; model
initialization seed 42 does not control the default clock-seeded DataManager.
C-TRN-12 must migrate the existing unconditional no-mutation-on-error worker
contract before using in-place GPU updates. These remain requirements, not
new completion evidence; native parity PASS without raw finite-state auditing
does not close the production oracle gate.

C-TRN-11 now has [production sampling evidence](../phase-5/sampling-order-evidence.md):
an offline seed-forwarding adapter over the pinned CLI confirms DISK completion
order can change consumed frames despite identical sampler seed. Explicit CPU
cache diagnostics reproduce frame order but still show cross-refinement state
differences. This corrects an earlier ordered-prefetch assumption; it does not
complete sampler parity, S00 or the formal quality/time gate.

C-TRN-10/11/12/13 的[S00生产观测证据](../phase-5/production-stage-oracle.md)
补充FP32/nonfused/CPU-B1真实六步、两次增长和完整checkpoint typed张量；
普通Rust门禁验证布局、finite、final/checkpoint一致与414通道噪声重算。
同seed帧序相同但最终84通道不同，完整RNG后态/顺序、Rust重放和默认变体尚未
验收；这些能力行的实现状态保持原值，appearance的观测不表示Rust实现已开始。

C-TRN-11的[真实生产采样后态](../phase-5/production-rng-state.md)将seed/frame证据
补充为完整MT continuation和持续group/epoch状态，正常fixture门禁消费；该受限
CPU/uniform/no-validation观察不提升其他随机源、DISK或全会话恢复状态。

C-TRN-04的[S00真实增长抽样观测](../phase-5/refinement-sampling.md)新增原始
weights/key/stable-rank/donor及CPU独立重放：2,385个key的冻结算子门限、完整
离散序/eligible均通过，涵盖两次真实LAS-growth和五个operator probe。仅为
P5-F02比较依据；完整设备refinement与状态迁移尚未接入，C-TRN-04保持未开始。

C-TRN-04的后续[WGSL donor算子](../phase-5/gpu-weighted-sampling.md)已完成
设备hash/key及完整稳定排序，直接消费同一原版golden的21个draw，完整离散序
精确一致，65,537源资源/故障恢复通过。它尚未接完整refinement owner的score/
模型迁移与增长发布，因此保持C-TRN-04及P5-F03原状态，不从算子推断全功能。
