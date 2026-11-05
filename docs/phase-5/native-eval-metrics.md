# S16.1 formal float evaluation metrics (limited seam)

P5-F02 remains current. `NativeEvalMetrics` consumes caller-supplied prediction
and GT float RGB pairs. This is the common PSNR arithmetic seam; it does not
render held-out images, own model/sampler/RNG/loss, or close S16/P5-F04.

## Original numeric semantics

Pin `9a24f09927944a795e7ba1bd8243a625bf419479`:

| Stage | Original source | Rust |
|---|---|---|
| Image SSE/MSE | `EvalMetrics.cpp:68`: cast each f32 input to double before difference, accumulate squared difference in double, divide by RGB element count | Same, no clamping or quantization |
| Image PSNR | `image_psnr` returns `(float)(10*log10(1/MSE))`; zero MSE→positive infinity | Round to f32 before retaining/aggregating |
| Scene PSNR | `TrainerCore.cpp:2320+`: sum vector<float> in double, average, return float | Same; images have equal weight regardless of dimensions |

The old implementation kept both PSNR stages in f64. The offline
[original-source observer](../../tools/native-eval-metrics-golden/README.md)
compiles the archived unmodified `EvalMetrics.cpp`, calls `image_psnr`, and
explicitly mirrors the identified TrainerCore aggregation seam. It uses a serial
(no OpenMP) observer build; this is not a complete reference training run.

The numeric fixture includes eight scenes: unequal image sizes, zero-MSE + finite
mix, signed zero, f32 0.1, negative/HDR values, large finite values, a one-ULP
near-match, and a three-image case distinguishing both rounding boundaries.
Each image and scene PSNR must match the original f32 bits; no tolerance widening.
MSE is an additional double diagnostic.

## Identity and publication

- Accept unique arbitrary dataset indices and nonempty unique string IDs,
  preserving caller order. Sparse indices such as 7, 3 are valid.
- The caller still supplies a single ID for each pair: this API cannot prove
  prediction/GT correspondence against an independent held-out manifest. That
  binding and endpoint/model identity remain required in S16.2+.
- Invalid shapes, zero dimensions, empty sets/IDs, nonfinite pixels and duplicate
  IDs/indices reject before publication. Finite values outside [0,1] pass through
  the same data_range=1 formula as the original function.
- `MetricFloat` is opaque; checked constructors prevent NaN/negative-infinity
  payloads. Checked JSON uses finite numbers or the explicit string `"+Infinity"`,
  never silently substitutes null. Public enum variants and old unchecked JSON
  methods are replaced by constructors and `try_*` methods; no production caller
  depended on them. Historical fixture readers elsewhere are unchanged.

## Resource and cancellation contract

Pixels are borrowed. This budget counts the output header, metric/ID capacities,
and validation heap payload, excluding borrowed input storage, allocator overhead,
call stack, and JSON serialization. A renderer using this seam must deduct its
own live image/model storage before supplying the remaining host budget.

Let N be the number of images and L total ID bytes:

- Result bound: `sizeof(NativeEvalMetrics) + N*sizeof(NativeEvalImageMetric) + L`.
- Validation bound: `sizeof(BinaryHeap<&str>) + N*max(sizeof(&str),sizeof(u32))`.
- Peak is the maximum: ID heap, index heap, and result allocations are sequential.

Metadata preflight uses checked arithmetic before any payload reserve. Both heaps
and all result/ID storage reserve fallibly. Heap push/pop cannot allocate after
reserve; cancellation is checked between operations (each at most O(log N)
comparisons). Result retention uses actual Vec/String capacities; exceeding the
admitted bound returns an error rather than increasing the recorded bound.

The pixel loop checks cancellation at most every 1024 pixels, then checks again
before publishing. Deterministic tests cancel at every computation checkpoint;
a separate test cancels before a later malformed pixel can be visited. Any
failure returns no partially published result. Key-string comparison and a
single ID copy remain ordinary standard-library operations.

JSON serialization is a separate allocating surface and is not covered by
`max_host_bytes`; this API does not claim a bounded streaming JSON writer.

## Evidence and remaining gates

- Numeric fixture: original C++ per-image/scene bits for eight scenes.
- Independent native observer: 256 new three-image scenes (seed `0x7ac2e571`),
  plus the fixture cases: 264 scenes match candidate f32 per-image and scene bits.
- Cancellation diagnostic, same 4096×2048 public call: previous request/return
  30099/230653 µs; repaired 25118/25134 µs. This measures one host sample;
  deterministic checkpoint tests are the correctness gate, not a timing cutoff.
- Capture helper requires explicit reference path/environment, a fresh or owned
  external root, and exclusive output publication. Intentional replacement needs
  `--replace-output` and is atomic; failure preserves the previous output.
- Focused Rust tests **12/12** and offline capture-path/failure tests **6/6** passed.
- Final required-GPU workspace verification **8/8 (221.7 s)**; workspace tests
  212.1 s; fixtures 100 / 8 format checks; docs 75 features / 102 files / 627 links /
  26 error codes. Command: `SPIRULA_REFERENCE_REPO=<reference>
  SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`.
- Evidence archive: `2026-11-05/native-eval-reviewed-20261105T111700`, with original source archive,
  observer/build provenance, initial Cursor snapshot hashes, independent 264-scene
  bit comparisons, before/after cancellation probe, path tests, final source/diff
  and complete verification log. This is arithmetic acceptance, not model/held-out
  rendering or full training acceptance.

A [restricted committed-model fixed-view consumer](native-fixed-view-eval.md) now
binds prepared held-out index/frame/camera and model/source-step without changing
training state. It is not the full default evaluation pipeline.

Remaining: complete held-out rendering with independent endpoint selection,
color-corrected metrics, SSIM/LPIPS, production worker/CLI integration, and the
paired Truck/bicycle/room final quality and full-training-time gates.
