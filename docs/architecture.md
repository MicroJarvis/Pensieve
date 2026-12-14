# Target architecture

## Goals

The rewrite must preserve the useful behavior of the C++ reference repository
while making ownership, testing, and portability explicit. The first release
target is a usable desktop application with a CLI, dataset loading, GPU
preview, training, checkpoint resume, and export. Large auxiliary pipelines
are added only after the core path is stable.

## Dependency direction

```text
spirula-ui ───────┐
spirula-cli ──────┼──> spirula-application
                  │          │
                  │          ├──> spirula-gpu     (P6-F07: presentation produce only)
                  │          ├──> spirula-render  (P4-F06: headless preview facade)
                  │          ├──> spirula-io      (dataset + preview request/PNG)
                  │          ├──> spirula-train ──> spirula-render ──> spirula-gpu
                  │          └──> spirula-core
                  └──> spirula-core
```

`spirula-application` exists as of P1-F07: unique session owner for admission,
cancellation, recoverable control history, snapshots/cursors, and a fake probe
worker. **AD-P6-F07-01** adds a narrow `spirula-application` → `spirula-gpu`
edge for presentation frame production only (no direct `wgpu*` in application
or UI; UI still consumes host `PresentedFrame` / Slint `Image` only).
**P4-F06** adds `spirula-application` → `spirula-render` for the headless
preview facade only (render owns `GpuContext` open/compose/pack/cleanup; not
the presentation edge) and uses `spirula-io` for the versioned preview request
plus opaque RGB8 PNG encode/publish.
P1-F09 supplies the early CLI; P6-F01 integrates full business services.
`spirula-train` owns step scheduling, not a second application state machine.
The [basic native RGB/YUV loss](phase-5/native-rgb-loss.md) belongs to train,
including its WGSL and host reduction. GPU only admits the narrow
`native-rgb-loss/1/layout1/pixels` dispatch; no new wgpu types or application
edges are exposed. Its raw pixel adjoints enter the existing native renderer
backward, while full strategy admission and resident loss remain future work.
The [weighted donor sampler](phase-5/gpu-weighted-sampling.md) also belongs to
train: WGSL key generation and stable radix sorting use the narrow
`native-weighted-sample/1/layout1` family in GPU. Its staged draw readback does
not yet migrate model state or switch the default refinement/worker path.

## Responsibilities

### `spirula-core`

Pure domain types and algorithms: camera models, transforms, scene and splat
data, configuration, validation, errors, IDs, progress values, and stable
serialization models. It must not depend on Slint, `wgpu`, an operating system,
or a specific dataset parser.

`ColorBasis` and `ActiveColorBasis` describe stored SH/SB rows and per-launch
activation without changing the stored stride or SB offset. These domain
layouts are independent of a renderer implementation.

`TrainingColorSpaces`, `WorkingColorSpace` and `PointToSplatTransform` own pure
CPU color declaration resolution and seed conversion using nalgebra. Transfer
curves are independent of storage encoding; IO/render must adopt the same
semantics for their future image/GT/GPU consumers.

### `spirula-io`

Dataset readers and writers, image and point-cloud access, checkpoint formats,
atomic persistence, cache policy, and export adapters. Format compatibility is
tested with fixtures and golden files. It owns no GPU resources.

### `spirula-gpu`

Adapter/device selection, queue and command submission, buffer and texture
lifetimes, shader loading, pipeline cache, synchronization, readback, and GPU
diagnostics. Public `wgpu` types stop at this boundary. Render/train consume
narrow typed wrappers with context/generation validation. P2-F03/P2-F04 prove
upload→compute→readback and P4-F02 proves resource sharing before expanding
the interface. A change to this boundary requires updating the runtime
contract and this document together; there is no implicit render exception.

### `spirula-render`

GPU-independent scene/render contracts plus GPU implementations for Gaussian
splat projection, sorting, rasterization, compositing, depth, preview
readback, saved training-forward state and hand-written raster/projection
VJPs. P4-F07 through P4-F10 own differentiable rendering and gradient checks.
The render API consumes domain data and submits work through
`spirula-gpu`.

### `spirula-train`

Training session state, step scheduling, loss computation, optimizer state,
densification, evaluation, stop/save/resume, and progress reporting. P5-F08
resolves compatible config into a capability-validated executable `TrainPlan`;
legacy field acceptance does not imply implemented training behavior. It calls
render and GPU services through explicit interfaces and never knows about
Slint widgets.

P5-F01 adds `TrainingWorker` on the application-owned thread. It calls the
existing `spirula-io` bounded loader and sampler, commits sampling only after a
successful `TrainingStep`, and sends bounded progress with nonblocking delivery.
The application adapter reuses existing run/command identity and stale-event
checks. It introduces no second application state machine; loss/Adam and the
complete reference training strategy remain later slices. A bounded GPU
forward/backward → host L2/Adam path, schema1 snapshot and early CLI/UI probes
already exist; these do not complete the strategy or product lifecycle.

The existing RGB8 training/resume entries now consume IO-owned
[prepared content identity](phase-5/prepared-dataset.md): the loader verifies
and decodes one owned byte buffer, while the worker binds the content digest
to its plan. Parsed metadata is shared without a full-scene clone. This does
not establish preprocessing/auxiliary-input parity or complete resume.
[C09](phase-5/c09-bounded-input-cache.md) uses the same loader for bounded
lookahead along the worker's issued epoch. Train owns the optional packed
GPU target slots and RGB8 color conversion in the device loss pack. The
context accounts their storage and submission lifetimes separately from
the optimizer's reported resident bytes.

The [native initialized model contract](phase-5/initialized-model.md) is owned
by train: `ReferenceSplatModel` moves all f32 seed tensors, retaining raw WXYZ,
full colors and inactive capacity. It exposes immutable layout/tensor views;
the historical SH0/f64 step, result and checkpoint have not adopted it yet.
Their representations are not silently interconverted.
The native model v2 retains the target color space; its CPU initializer uses
the [shared point-to-splat conversion](phase-5/seed-color-conversion.md).

The [3dgs strategy parity plan](phase-5/spirula-3dgs-parity-plan.md) specifies
the next training boundary: extend the existing TrainPlan with effective
strategy consumers and source/data identities; train owns loss, optimizer,
refinement, appearance state and their planned WGSL families under
`crates/spirula-train/shaders/`. Render continues to own projection/raster/VJP
math and shaders. GPU owns opaque buffers and validated family/version/layout
dispatch. Planned device-resident forward/loss/VJP/update share opaque handles;
`wgpu*` types remain entirely in `spirula-gpu`. No second configuration engine,
application state machine or reference runtime dependency is introduced.
Only committed model generations are exposed to eval/checkpoint/viewport
readers, with bounded snapshots and explicit in-flight failure semantics.
These are design requirements, not implemented GPU residency claims.

[T03](phase-5/t03-q1-growth-and-host-memory.md) adds a device-only native render
request bound to the committed slot and logical capacity. Configured Q1 training
can release dense host parameters and moments between commits. Train admits
readback and host allocation before materializing for growth, fallback, or export.

### `spirula-application`

Unique logical session owner: command admission, Stop/Shutdown control, cancel
token, recoverable control history, snapshots/cursors, bounded notify fanout,
a fake probe worker (P1-F07), optional rotated disk diagnostics (P1-F09),
(P6-F07) an application-owned presentation owner that opens `GpuContext` and
publishes host `PresentedFrame` values through a capacity-1 latest-frame slot,
(P4-F06) one `Preview` command that loads via `spirula-io` and renders via
the render-owned headless facade, and an opt-in
[`run_native_owner_bridge`](phase-6/native-owner-session-bridge.md) that runs
bounded `NativeModelOwnerStep` iterations with typed progress/terminal events,
admitted through formal
[`NativeOwnerStart`/`NativeOwnerStop`](phase-6/native-owner-session-cmd.md)
on the existing `submit` mailbox (does not create a second session SM or
replace the historical training worker). State mutations are serialized
through one owner mutex (callers and the mailbox loop); UI/CLI must not
duplicate the business state machine. Public deps: `spirula-core`, narrow
`spirula-gpu` for presentation and this bridge (AD-P6-F07-01), `spirula-io`,
`spirula-render` for preview and `spirula-train` for early
training/snapshot/resume bridges. Complete shared training/eval lifecycle
integration remains pending under P6-F01. Bindings:
[phase-1/application.md](phase-1/application.md),
[phase-1/cli.md](phase-1/cli.md),
[phase-4/preview-output.md](phase-4/preview-output.md),
[phase-6/presentation-path.md](phase-6/presentation-path.md),
[phase-6/native-owner-session-bridge.md](phase-6/native-owner-session-bridge.md),
[phase-6/native-owner-session-cmd.md](phase-6/native-owner-session-cmd.md).

### `spirula-ui`

Slint components, screen state, commands, validation feedback, and event
subscriptions. UI code presents application state; it does not parse datasets,
create GPU pipelines, or implement training rules. P6-F07 adds host-frame →
Slint `Image` upload (software renderer allowed) without depending on
`spirula-gpu` / `wgpu*`. Opt-in
[`NativeOwnerViewModel`](phase-6/native-owner-ui-bridge.md) polls
`NativeOwnerPresentation` start/stop/snapshot without paths or GPU types
(compatibility probe). Prefer
[`NativeOwnerSessionViewModel`](phase-6/native-owner-ui-session-model.md) for
the formal `submit` mailbox path (host configures paths; Slint only sees
scalars/strings). Existing training-preview / presentation-probe binaries
stay unchanged.

### `spirula-cli`

Argument parsing, presentation, and SIGINT. CLI commands call the same
application/session services as the desktop UI (P1-F09). Allowed workspace
deps are `spirula-core` and `spirula-application` only (no direct
IO/train/render/GPU). Opt-in `train-native-owner` streams
[`run_native_owner_bridge_from_dataset`](phase-6/native-owner-cli-adapter.md)
JSON lines without replacing historical `train` availability claims.
Bindings: [phase-1/cli.md](phase-1/cli.md),
[phase-1/workspace-checks.md](phase-1/workspace-checks.md),
[phase-6/native-owner-cli-adapter.md](phase-6/native-owner-cli-adapter.md).

## GPU strategy

The portability baseline is `wgpu` with WGSL shaders. P2-F01 pins `wgpu`
30.0.1 in `spirula-gpu`, enumerates adapters, and negotiates required/optional
features and limits (`ResolvedLimits` keeps required floors). P2-F02 adds a
session-owned `GpuContext` (instance/adapter/device/queue, `DeviceHandle` with
context id/generation, explicit close/`reopen`, lost latch + owner poll; no
global singleton, no auto-rebuild). P6-F07 lets application open a context for
presentation produce only; device open still does not imply compute/train or
wgpu surface present readiness. Bindings:
[phase-2/gpu-adapter.md](phase-2/gpu-adapter.md),
[phase-2/device-context.md](phase-2/device-context.md),
[phase-2/gpu-resources.md](phase-2/gpu-resources.md). P2-F03 adds narrow
buffer/RGBA8 texture staging upload/readback with explicit submit/wait/map and
scoped accounted-byte budgets — not a general wgpu mirror. P2-F04 (已完成)
adds session-owned WGSL compute pipeline key/cache and a minimal affine-u32
proof on top of P2-F03 staging (layout epochs v1/v2 same ABI for key
invalidation only). P2-F05 (已完成) maps wgpu error scopes / submit / lost to
stable `SP-GPU-*` with a GPU-local bounded diagnostic ring and latched
post-submit wait failures (not application session history; P6-F01). Surface
smoke is P2-F06 (已完成): headless affine compute smoke with Fail reclaim, plus
an honest surface **unsupported** gate that will not forge a window
(`spirula-gpu-smoke`; present not verified). **P2-F08 owns real surface present
verification** (added 2026-10-27): real-window surface config,
`Surface::get_capabilities` + format/present-mode negotiation,
`CurrentSurfaceTexture` policy, and Layer C visibility evidence (readback or
`Queue::present` alone is not enough; surface vs device loss distinct) — the
only remaining Phase 2 exit condition
([phase-2/gpu-surface-present.md](phase-2/gpu-surface-present.md)).
Packaging is P2-F07 (已完成;
[phase-2/cli-package.md](phase-2/cli-package.md)). Presentation (P6-F07) owns a
transient GPU context for probe frames; diagnose/smoke/train/preview remain
separate. Real host OOM
remains unsupported; the 60 s stall watchdog stays deferred. Bindings:
[phase-2/gpu-pipelines.md](phase-2/gpu-pipelines.md),
[phase-2/gpu-diagnostics.md](phase-2/gpu-diagnostics.md),
[phase-2/gpu-smoke.md](phase-2/gpu-smoke.md).
Each GPU feature has a CPU reference or deterministic fixture where practical,
followed by a GPU tolerance test.

The rewrite should avoid translating the entire CUDA/Vulkan implementation in a
single step. Kernels are ported by family: data upload, projection, tile/bin
construction, sorting, rasterization, backward pass, optimization, and
densification. Shader layouts and numeric precision are recorded as contracts.

## Runtime model

The application owns one session state machine. Commands enter through a
bounded channel, workers publish typed progress/events, and cancellation is
cooperative. The UI observes events and submits commands. The CLI renders the
same events as text. Control history, snapshot cursors and bounded
notifications isolate slow consumers; source sequence gaps and resync are
explicit. A cancellation mailbox remains responsive under full queues. GPU
work is isolated behind a worker/context so device loss or a pipeline error
becomes an observable session failure. Resource accounting and per-stage
measurements are defined in P1-F08
([docs/phase-1/performance.md](phase-1/performance.md)) and continue in each
slice, before P9 aggregation.

## Training execution contract

This section is an effective architecture contract for the native training
path. It turns the principle of minimizing CPU/GPU transfers into observable
requirements. The archived [compute architecture proposal](research/rust-training-compute-architecture.md)
remains a proposal; it cannot introduce a crate, public type, or execution
path by itself.

### Diagnostic baseline and interpretation

The 2026-12-14 first-3,000-step comparison found a large implementation-path
gap: Rust's average step was about 637.68 ms and roughly 57.4 times the paired
C++ diagnostic interval. The aligned Rust interval moved about 177 MB in both
directions per ordinary step and accumulated about 507 GB of host/device
traffic. The run also observed fragmented submission, wait, and map activity
and a default path that executed split projection/backward/update rather than
the requested fused path. These numbers are diagnostic, not a final
cross-backend benchmark: the reference and Rust backends, random sources, and
timing boundaries are not fully identical.

The evidence therefore identifies an implementation path divergence, not an
invalid GPU-resident design. Until C00 reconciles the counters, reports must
keep submission/wait/map counts and their accounting version explicit (the
historical records contain both 9- and 10-map readings).

### CPU/GPU ownership and data flow

The CPU control plane owns configuration resolution, capability and memory
admission, sampling/IO prefetch, cancellation, save/evaluation scheduling,
event publication, and explicit fallback decisions. The GPU training owner
owns the model parameters, optimizer moments/counters, quantized state,
appearance intermediates, raw RGB16 targets, forward state, pixel/splat
scores, gradients, and resident refinement statistics for the lifetime of a
committed model generation.

For a normal warm step, the data flow is:

```text
CPU control + bounded input cache
        │ small inputs / handles / control scalars
        ▼
GPU: projection → sort → raster → appearance → loss/SSIM
    → appearance VJP → raster/projection VJP → update/quantize/refine
        │ scalar metrics + required control state only
        ▼
CPU event publication / save / evaluation admission
```

Full-resolution rendered images, pixel gradients, full model gradients, and
optimizer buffers must not cross the boundary in an ordinary warm step. A
host copy is allowed only when it is the declared consumer for evaluation,
checkpoint/export, bounded cache fill, or an explicitly recorded fallback.
The default CLI path (`train --dataset` → configured native train →
`NativeTrainingWorker`) must attempt this GPU appearance and resident chain;
CPU appearance or staged full-model exchange may not be a silent fallback.

### Residency, generations, and publication

The training owner keeps device-resident state across warm steps and validates
every handle against `context_id`, `context_generation`, and submission
completion. Growth, relocation, quantization rebinds, and buffer replacement
are two-generation operations: capacity and peak bytes are checked before
emission, the old generation remains valid until the submission completes,
and only the validated new generation can be published. A failed, cancelled,
over-budget, or device-lost step publishes no model, optimizer, sampler, or
refinement mutation; recovery starts a new owner generation according to the
existing loss/reopen contract.

Steady-state host mirrors of the full model, gradients, moments, or appearance
images are not part of the resident design. Any diagnostic mirror must declare
its owner, byte budget, lifetime, and consumer in telemetry. Materialization
for save/evaluation/export is a committed-generation read, never an implicit
per-stage synchronization.

### Submission, synchronization, and fallback

One training worker owns the encoder for one logical step. Dependent kernels
are encoded as one batch where the resource contract permits; the worker does
not submit/wait/map after every stage. GPU completion and validation precede
`StepCommitted`, `Saved`, evaluation, and externally visible snapshots. Stop,
cancel, and failure paths may wait for in-flight work but must not expose a
partial step or reuse an arena, frame, readback, or budget before completion.

The C00 warm-step target is at most 3 submits, 2 waits, and 2 maps; the final
engineering target is 1–2 submits, at most 1 wait, and at most 1 map. These are
measurement gates, not claims about the current implementation. A requested
fused mode is counted as fused only when the fused kernel family actually
executes; otherwise telemetry must report `split` and the reason. Every CPU,
staged, full-materialization, capability, budget, validation, or device-loss
fallback is recorded per step with a stable reason and remains visible in the
performance artifact.

### Stage timing and evidence

Every performance run records the same step interval and separates cold/warm
steps. At minimum, each stage reports step id, execution mode, CPU encode time,
GPU timestamp (or an explicit unavailable reason), queue idle time, H2D/D2H
bytes, submit/wait/map counts and time, allocations, resident bytes, peak
bytes, and fallback reason. Overlapping GPU work and host waits are annotated
instead of summed twice. C++ and Rust comparisons use the same input identity,
resolution/frame order, seed semantics, build identity, device/backend and
timing endpoints; profiler runs are separate from wall-clock runs. C00 owns
the first reconciled 300-step and million-splat baseline, while C02–C11 must
repeat the same report after each path change.

The absence of a timestamp, memory query, or device capability is an explicit
`unavailable` field with command, environment, and reason. Missing telemetry is
not evidence of zero transfer, zero synchronization, residency, or fused
execution.

## Frozen runtime contracts

Phase 0 freezes the contracts every later crate implements: typed errors and
stable codes, command/event envelopes, the session state machine and
cancellation, the GPU resource/shader boundary, and format versioning. They are
recorded in [docs/phase-0/runtime-contracts.md](phase-0/runtime-contracts.md).
P1-F01 implements that error catalog in `spirula-core` (`ErrorCode`,
`DomainError`, context keys, CLI text and exit codes). P1-F02 implements the
training-config document in the same crate. P1-F05 implements atomic publish,
orphan recovery, the temp harness, and config filesystem save/migration in
`spirula-io` ([docs/phase-1/atomic.md](phase-1/atomic.md)); checkpoint bundle
markers stay in P5-F05. P1-F03 implements the cooperative cancel token and
progress/terminal payloads in `spirula-core`; the application owner is
`spirula-application` (P1-F07, [docs/phase-1/application.md](phase-1/application.md)),
training scheduling stays in P5-F01, and full integration in P6-F01. The
primitive contract is [docs/phase-1/cancellation.md](phase-1/cancellation.md).
P1-F04 adds the CPU math, pinhole projection, similarity, and splat value
checks in [docs/phase-1/geometry.md](phase-1/geometry.md). Fisheye and other
lenses stay in P3-F01; scene files stay in P3-F05; splat files stay in P3-F06.
The CPU vector, matrix, quaternion, and linear-system implementations use
`nalgebra`; `spirula-core` retains only standalone validation and row-major /
`wxyz` conversion functions required by the existing contracts.
P1-F06 fixes the workspace verification entry, lint inheritance, architecture
path-edge policy, and CLI entry-adapter rule in
[docs/phase-1/workspace-checks.md](phase-1/workspace-checks.md). P1-F08 adds
versioned performance reports (accounted bytes, phase budgets, provenance
hashes, explicit unavailable GPU/OS/timestamp fields) in `spirula-core` /
`spirula-io` ([docs/phase-1/performance.md](phase-1/performance.md)). A crate does
not define its own error string, event shape, or schema version; it implements
the catalog and envelope in that document.

## Compatibility model

The C++ reference checkout (`SPIRULA_REFERENCE_REPO`, default
`../spirula-studio`) is the behavior reference. Existing dataset formats, camera conventions, checkpoint metadata,
and exported assets are preserved through adapters and golden fixtures. Any
intentional format change requires a versioned migration and a rollback path.
The pinned commit, toolchain and build/test entry points are recorded in
[docs/phase-0/reference-baseline.md](phase-0/reference-baseline.md).

## Testing model

Every feature must pass the narrowest useful tests first, then the complete
workspace checks. Important categories are pure unit tests, parser and format
fixtures, CPU/GPU parity, render image tolerances, checkpoint round trips,
headless application integration tests, and Slint UI behavior tests. The first
checksummed fixture set is described in
[docs/phase-0/fixtures.md](phase-0/fixtures.md).

## Execution and evidence gates

[Development gates](development-gates.md) define per-feature acceptance for
forward/backward gradients, executable capabilities, resource budgets,
Slint presentation copies, full-state resume, early CLI packages and external
tool provenance. [OOOSplat / Brush review](research/ooosplat-brush-review.md)
records the pinned sources and accepted lessons. The stack remains Rust /
Slint / wgpu / WGSL; Brush is a development reference, not a runtime engine.
The C++ checkout remains the compatibility authority.

P6-F07 (已完成, tip `82adae0eebbb1f1a0f20ddfec1d7dd824ae7006c`) is the early
presentation spike after Phase 2 packaging: Slint 1.18 + `renderer-software`,
wgpu 30.0.1, application→gpu presentation produce, readback→host→Slint `Image`
upload, measured copy bytes/sync points / host produce→deliver latency,
capacity-1 latest-frame backpressure, CUA-visible software draw. Process-wide
CPU total peak was **not** measured; app software rendering notifier may stay
unverified (`Unsupported`). Does **not** claim zero-copy or wgpu surface
present. See [phase-6/presentation-path.md](phase-6/presentation-path.md).
P2-F07 (已完成, tip `17c1202a6a2b70183192a1367d96ffbb0e992e67`) packages the
minimal CLI + GPU diagnose/smoke binaries via `spirula-xtask` without adding a
CLI→GPU edge; see [phase-2/cli-package.md](phase-2/cli-package.md). P4-F06/P5-F07
add real workflow samples; P9-F04 covers signed multi-platform installers.
P5-F05 saves full optimizer/scheduler/RNG/sampler/refinement state through
versioned immutable checkpoint generations; P5-F07 verifies new-process resume.
Phase 2 exit stays open while surface present remains unverified — completing
P2-F01–P2-F07 and the P6-F07 tip does not close that exit; **P2-F08 is the
owner of that remaining condition** (未开始; unsupported host records and
software paint must not be read as present completion or as an automatic
lowering of the Phase 2 exit; see
[phase-2/gpu-surface-present.md](phase-2/gpu-surface-present.md)).
Train and P6-F03 navigation remain unwired; P4-F06 wires CLI `preview` through
the shared application session (UI viewport still later). P3-F01 is **已完成**
(landed on main; code tip `37b7a734fe0f7126a51fa86bd9ec5d2ece6dd758`; see
[phase-3/camera.md](phase-3/camera.md): four models / three tiers / CameraMath
goldens / SourceCamera + DistortionFit LM/Lawson/ladder; orthographic
explicitly unsupported; active source `-1` vs original metadata). Plan
current work is **P3-F02** (**HOLD** on `codex/p3-f02` until independent
review; [phase-3/image-orient-mask.md](phase-3/image-orient-mask.md) covers
C-DATA-07..10 multi-format decode, EXIF bake, mask flip/offset EDT,
depth/normal in `spirula-io` with admitted session commands).

P4-F03's [projection/tile contract](phase-4/projection-tiles.md) places domain
projection math and WGSL source in `spirula-render`; `spirula-gpu` owns the
opaque three-buffer pipeline dispatch and resource validation. Projection shader
v2/layout2 adds a seventeenth output word for dimensionless native view radius;
source splat input remains 64 bytes and legacy v1/layout1 is still admitted.
Render owns its formula and clipped-AABB gate; `NativeForwardState` exposes a
borrowed full-capacity iterator, and train owns future camera-max accumulation
and optimizer consumption. See [native view radii](phase-5/native-view-radius.md).
No public
wgpu boundary changes. CPU f64 reference, f32 GPU, capability rejection,
checked count preflight, explicit readback and scoped byte accounting remain
mandatory; source-major output is sorted only in P4-F04.

P4-F04's [sort/raster contract](phase-4/sort-raster.md) reuses that private
three-buffer ABI for the `sort-raster` family (`keys` /
`histogram`/`prefix`/`scatter` / `ranges` / `raster`). `TileBins` v2 carries
`projection_alpha_cutoff`; raster cutoff below it is rejected. GPU performs
sixteen 4-bit stable LSD rounds and conic coverage.

P4-F05's [compositing/depth contract](phase-4/compositing-depth.md) adds the
`compositing` v1 family (`composite` entry) on the same three-buffer ABI via
`dispatch_compositing`. Public entries consume `RenderRequest` and chain
F03→F04→F05; prepared bins/colors stay private. `wgpu*` types remain inside
`spirula-gpu`. CLI image packaging stays P4-F06.

P4-F09 adds the narrow `GpuContext::dispatch_projection_vjp` family on the
existing three-buffer render ABI (uniform16, storage read, storage read-write).
The family/version/entry/layout guards remain in `spirula-gpu`; the shader,
parameter math and CPU reference stay in `spirula-render`. No `wgpu` type or
new application/UI dependency crosses this boundary. See
[projection VJP](phase-4/projection-vjp.md).

P4-F10 adds `dispatch_raster_vjp` on the same narrow three-buffer ABI. It
accepts only raster-vjp v1/layout1 clear+raster_vjp entries; render owns
portable u32 CAS accumulation, replay, statistics and preflight. See
[GPU backward](phase-4/gradient-aggregation.md).

The early milestone probe `produce_training_frame_once` invokes the train
service, converts the final host image into `PresentedFrame`, and lets
`spirula-ui` assign the Slint `Image`. The UI probe does not parse datasets or
own GPU resources; persistent runs, checkpoints, and session commands remain
later integration work. Early CLI `train` uses the same application owner via
`produce_training_png_*` so PNG encode/atomic publish stay behind the
application→io edge rather than a CLI→io dependency.


P5-F02 的[原生模型渲染消费](phase-5/native-color-rendering.md)将只读
`ReferenceModelTensors` 领域借用置于 core，由 train 保留模型 owner 并 re-export
旧路径。render 的 bounded snapshot 复用投影/排序/合成/raster owners，新增
SH/SB 颜色 WGSL family 和原始 WXYZ 存储适配；[投影归一化修正](phase-5/projection-normalization.md)
使 CPU/GPU 投影与 VJP 均包含原生入口的 normalize。UI/application 不直接访问这些
张量。它不是第二个训练状态机，亦不替代尚未接入的 native optimizer/生命周期
预算及完整结果/checkpoint/viewport owner。


P5-F02 的[原生 FP32 更新](phase-5/native-fp32-update.md)由 train 拥有完整容量
moments/counters 与 WGSL；render 的模型内容 digest 绑定反向结果，train 在相同
模型上验证 staging 后原子发布。GPU 只增加受 family/version/entry/layout 守卫
的 128 B uniform 三 buffer dispatch，不外泄 wgpu。此阶段仍上传/读回，并非
常驻训练 owner；旧 production step 和 schema-3 payload 保持原消费契约。
