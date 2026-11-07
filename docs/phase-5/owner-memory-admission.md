# Owner-based step memory admission (P5-F02 / S01.3)

New TrainPlans use schema **6** and sign the explicit memory contract
`existing-sh0-gpu-loss-native-init-v4`. Schema 5
(`existing-sh0-gpu-loss-snapshot-v3`) remains a historical reader. The contract
covers the existing SH0 training step payload **plus** independently signed
native-initialization layout facts. It still does not cover all reference
training lifetimes. S01.3 remains open for the additional owners listed below.

## Reproduced defects and replacement

With 65 source points and a 1×1 image, the previous plan reported 3,640 model
bytes instead of the actual `TrainableSplat` payload of 7,280 bytes. Setting
`cap_max=2` reduced its estimate to 112 bytes even though the current seed path
still constructs all source points. Its pair estimate also missed the actual
65 overlapping tile pairs. These failures are regression-tested against the
public renderer bounds and `size_of` of the real host types.

New planning uses the current source count, never silently truncating it to
cap_max. Zero points retain a one-source planning floor; this does not provide
the missing random/reference initializer or make an empty dataset trainable.
The exact reference initialization/capping/preallocation count must become a
prepared model fact in S03 before full strategy admission can close.

| Owner | New step payload calculation |
|---|---|
| Parameters | source count × `size_of::<TrainableSplat>()`, currently 14 f64 / 112 bytes |
| Adam | Two `[f64;14]` arrays plus the existing 64-byte accounting slack |
| Summed gradients | source count × `size_of::<ParameterGradient>()` plus 256 bytes |
| Render request | source count × `size_of::<GaussianSplat>()` |
| Batch RGB8 | maximum batch frames × maximum pixels × 3 |
| Loss | One sequential frame's configured native loss graph (RGB/YUV/L1/L2/SSIM) plus f32 render/target staging; explicit non-default `LossOptions` retains the diagnostic f64 target/`PixelGradient` path |
| Forward/backward | [Render owner's bounds](render-resource-bounds.md), including pair caps, saved state, packed inputs, staging and outputs |
| Adam candidate | Candidate parameters and both candidate moment arrays, after per-frame scratch is released |
| Snapshot | A second typed model + Adam payload retained while the live state remains resident |

Host peak is batch RGB8 plus the maximum simultaneous forward, configured loss,
backward,
update or snapshot payload, with persistent model/Adam/summed gradients included
in each stage. Categories are diagnostic components rather than a sum of all
fields: saved forward state is already part of the appropriate render-stage
bound. The snapshot owner is the typed model plus Adam payload; JSON encoding
and atomic publication are persistence costs, not hidden host bytes. Growth and
appearance arrays remain outside this explicit step scope.

Schema 6 **signs** `native_init` facts (`source/distinct/count/capacity`,
SH/SB identity, `initialization_peak_bytes`, `retained_payload_bytes`) derived
from the same `ReferenceModelLayout` / `SeedLayout` used by
[native production init](native-production-init.md). This is budget-fact
consistency for the opt-in path, not a claim that `resolve_train_plan` already
rejects insufficient native budgets. Default resolve still gates only on the
SH0/f64 step `host_peak_bytes` so large cap/preallocate native peaks cannot
block legacy-worker planning under the same `PlanBudget.host_bytes`. Before any
large native allocation, `admit_native_production_layout` requires exact fact
equality and refuses when **either** the caller allowance **or**
`plan.budget.host_bytes` is below the signed native peak/retained. The default
worker and native owner are mutually exclusive, so their payloads are not
summed and native retained does not replace still-live legacy parameter/moment
accounting. Only the native-init fields must match the owner exactly;
whole-run `host_peak_bytes` need not equal the initialization peak. Full native
lifecycle admission and a dedicated native execution resolver remain open; this
slice does not close S01.3.

Device peak is the maximum of forward, configured GPU loss and backward stage
totals. The loss graph uses its RGB/SSIM and multiscale bounds; the maximum
individual loss buffer is admitted separately. See [worker GPU loss](worker-gpu-loss.md).
The current optimizer is on the host; no persistent device model is invented.
`max_buffer_bytes` is the owner's largest individual buffer requirement and
is negotiated separately against the adapter's `max_buffer_size`. Total
device peak is checked against `PlanBudget.device_bytes`. The loader/worker
and step runtime checks continue to enforce their actual budgets and actual
Vec capacities. At loss entry both CPU and GPU callers deduct their live model,
Adam, summed gradient, request, saved forward and f64 target payload. The loss
owner admits f32 staging plus the complete graph before conversion and passes
only the remainder after actual staging capacities to the graph. A real GPU
regression covers graph-alone budget rejection after forward, unchanged
parameters/moments, zero live GPU bytes and successful retry. This runtime fix
does not change the signed estimator by itself. The subsequent schema-4
migration versions the configured-loss/snapshot estimator and freezes the old
schema-3 layout/formula; old exact-budget plans remain readable. Per-buffer storage binding and dispatch limits remain enforced
by the real GPU execution owners.

## Version and compatibility

The memory-contract tag participates in the digest. Missing or unknown tags
under schema 6 are rejected. Historical schema-1 families and schema 2/3/4/5 keep
their original estimator, field presence and signed bytes; they are not
reinterpreted with the new formula. The old erroneous formula now exists only
in `historical_strategy_memory` and `historical_step_memory` for preservation of those payloads.
Schema 5 keeps the GPU-loss step estimator without `native_init`.

Schema-2 plan/checkpoint fixtures were generated by the real writer at
`8244a0cac7b1ae0cbbb2950b836f3216ad4ded57`, with nonzero moments and sampler
cursor. [Historical writer reproduction](../../tools/train-plan-compat/README.md)
now covers seven families (including archived schema-5 `gpu-loss-v5`). Explicit `re_admit` creates schema 6 and a new digest;
it never rebinds old checkpoints. See [compatibility](train-plan-compatibility.md).

## Verification and scope still open

Tests reproduce old model/count/adapter failures, compare new results against
renderer-owned bounds, check exact/one-byte-less host/device/per-buffer
admission, preserve all historical families and reject wrong contract tags.
A real 65-source, 17×9 GPU training step runs under the admitted exact device
budget, updates the model/Adam, and returns allocation accounting to zero.

This is not a whole-process or complete-reference memory guarantee. Parsed
dataset/plan copies, loader cache/decode/path metadata, quantization/appearance,
growth/state migration and checkpoint/export encoding buffers still need their
own integrated bounds. Snapshot lifetime is included in the schema-4/5/6 typed
host peak for the default step. Schema 6 signs native initialization peak and
retained facts, but does not close the rest of S01.3. Custom loader capacities
are not present in DatasetSummary; worker validation is therefore still required
after plan admission. CPU-reference step budgeting and full legacy CLI resume
are also outside this slice.

P5-F02 stays current; no final PSNR, wall-time or complete S01.3 acceptance is
claimed from these resource tests. The `aa87329` native-owner bind remains
opt-in; its full verify evidence is recorded with the schema-6 budget slice,
not backdated onto that commit alone.

## FT1 native setup admission

The native owner now uses `NativeOwnerSetupBounds` before allocating its model,
optimizer, uniform sampler and trace ring. It derives initialized count,
allocated capacity and complete SH/SB storage from `ReferenceModelLayout`;
initialization scratch and simultaneous retained owners contribute separate
stage peaks. `with_prepared_input` and `with_plan_config_bytes` compose the
immutable prepared dataset / frame-content payload and the retained
plan+config+prepared-digest copies (typed shells + inspectable capacities;
Vec shell behind `Arc<Vec<FrameContent>>` charged once; BTreeMap
nodes/unused slots and Arc control blocks outside; targets counted once) so
setup peak is
`prepared_input + plan_config + max(init, simultaneous_without_live)`.
Formal aux header scratch, bridge/constructor batch preflight,
init/lifecycle/sampler/sink, and every runtime `retained_step_owner_bytes`
path deduct that live metadata first without rewriting the public
`image_identity_bytes() -> u64` API. See
[native owner](native-model-owner-step.md) and [FT1 evidence](ft1-input-split.md).

`NativeOwnerSetupBounds` remains a model/setup-stage bound, separate from the
schema-5 historical step contract above. Plan integrity is an earlier, disjoint
startup stage: constructor admission takes the larger of setup and
`prepared_input + plan_config + plan_integrity_scratch`. Small fixtures can be
dominated by config parsing rather than model allocation. Exact/minus-one tests
exercise both boundaries; the raw setup bound alone does not promise that the
entire constructor can run within it. Signed plans/checkpoints are unchanged.

Formal `spirula train` uses two-phase
setup admission: early reject charges prepared input plus pre-plan material
(`size_of::<MaterializedConfig>() - size_of::<TrainConfig>()` + TrainConfig
payload once + unknown Vec backing + preset capacity) before GPU; after
capability, unknown/preset move into the plan request and are released, then
final admission measures the owner config **clone** capacities and the outer
retained `effective_config`, separately admits integrity scratch, emits one `SetupAdmitted`
(`prepared_input_bytes`, `plan_config_bytes`, `outer_config_bytes`), and only
then starts the bridge/model. Dataset paths move rather than clone; request
config/eval strings are charged while materializing and released before prepare.

The FT1 configured native path also admits these managed lifetimes:

- Config: same-handle file metadata and capped cancellable reads reject truncation
  and growth. Allocation-free JSON/document bounds include source, tree, default
  and assigned string copies, root slots and occupied seen keys. Consuming
  training parts releases source/baseline and moves unknown strings. Canonical
  output has exact reserved backing; numeric fragments use bounded stack formatting.
- Strategy: the new bounded path reuses presets/macros and restores explicit
  fields through the existing codec one field at a time. It admits config clones,
  literal assignments and per-field parse scratch; the historical strategy reader
  and pinned source evidence remain unchanged.
- Input: shared COLMAP parse charges previous tables while the next raw file
  overlaps. Prepare admits parsed input, frame-content backing and its actual
  64 KiB hash buffer before scanning; retained capacities are checked afterward.
- Plan: canonical serialization is admitted before producing its text, then
  validation/resolve copies and catalog-derived consumers are admitted. Digest
  streaming needs sort-index backing plus 64-byte hex output. Integrity validation
  deducts prepared input and retained plan/config first.
- Loader/step: future occupied typed BTree entries, exact deque/worker backing and
  typed loader shells are admitted at construction. Decode reserves the existing
  cache/in-flight envelope; exclusive synchronous B1 graph execution instead
  charges quiescent cache plus owned RGB/path. Before default loss allocation,
  B1 compares the loss-stage peak with the remaining host budget and trims only
  enough unpinned LRU RGB cache to cover a reclaimable deficit. The trim rejects
  queued/pending/in-flight work and cancellation, visits each initial entry at
  most once, and credits only capacities actually dropped. Pinned RGB, owned
  output, metadata and deque backing stay charged. Both CPU and GPU loss paths
  propagate the credited remainder into subsequent scoring/backward/update;
  conservative split-batch paths retain their original envelope. No cache or
  owner limit is raised. Render/loss/update deduct resident
  input, plan/config, model/lifecycle, sampler, trace and loader payloads.

Host/device caps remain 512 MiB each. These bounds cover inspectable managed
payload, excluding allocator/RSS, opaque BTree nodes, Arc control blocks, worker
stacks and driver-internal allocations. Appearance, growth, persistence and
default-medium execution remain later FT stages; this does not close full S01.3.
Final commands and evidence are recorded in [FT1](ft1-input-split.md).

## Historical schema-5 verification

2026-11-02, macOS / Apple M5 Max / Metal:

- Old implementation: three of four initial admission regressions failed
  (model/count/limit errors); the exact-formula boundary case alone passed.
- New owner-admission suite **7/7**, historical compatibility **8/8**, runtime
  GPU budgets **4/4**, worker integration **14/14** passed with required GPU.
- The 65-source / 17×9 actual update admitted host 258,019 bytes, total device
  46,864 bytes and largest buffer 15,408 bytes. Independent GPU accounting
  peaked at **44,368 bytes** and returned to zero. Parameters changed and Adam
  advanced to step one under the admitted device cap.
- Fresh archived historical writers reproduced all **16 plan/checkpoint files**
  byte for byte, including schema 2.
- With `SPIRULA_REFERENCE_REPO` pointing to the clean pinned reference and
  `SPIRULA_REQUIRE_RENDER_GPU=1`, `cargo run -p spirula-xtask -- verify`:
  **8/8 passed, 120.2 seconds** (fixtures/docs/policy/reference, fmt/check,
  workspace tests, clippy and diff).
