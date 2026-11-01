# Existing GPU step payload budgets (P5-F02 / S01.3 repair)

This repair enforces the worker's remaining host budget and the plan's total
device budget in the existing SH0 GPU forward/backward plus host Adam path.
It does not complete S01.3, reference initialization, growth migration, or a
device-resident optimizer. The historical estimator remains frozen; new plans use the limited
[owner-based step contract](owner-memory-admission.md). For broader gaps see
[TrainPlan limitations](train-plan.md).

## Reproduced failure

Before the repair, `GpuTrainingStep::execute` ignored both `plan` and
`StepSchedule.kernel_host_byte_budget`, and passed default resource caps to
the render owners. On Apple M5 Max / Metal, both regression cases completed
an update incorrectly:

- Kernel host budget of one byte.
- A live GPU buffer occupying all but four bytes of the plan's device budget.

Both tests failed against the previous implementation because `execute`
returned `Ok`, rather than merely failing a speculative estimator assertion.

A separate CPU owner probe also confirms the still-open plan estimator defect:
65 coincident splats in a 1×1 pinhole image emit 65 real tile pairs. With SH0,
the plan reports model bytes 3,640 versus the actual `TrainableSplat` payload
7,280, and pair bytes 1,024 versus the actual `TilePair` payload 1,040. This
is evidence against the estimator, not a regression frozen as correct behavior.

## Ownership and accounting

The payload scope matches the render owners: logical Vec capacities and
accounted GPU buffers/staging, excluding driver, allocator overhead, stack,
and process RSS. The worker already reserves loader/cache, batch RGB8, and
sampler payload; the step consumes the remaining host allowance.

- The host cap is the minimum of the plan budget and worker allowance.
  Charge actual parameter capacity using `size_of::<TrainableSplat>()`
  (14 f64 values), actual Adam moment capacities, and accumulated parameter
  gradients before allocating step scratch.
- Reserve the temporary `GaussianSplat` request before constructing it with
  explicit capacity. Forward receives the remaining host allowance and
  device allowance; nested tile/sort/composite preflights remain the owners
  of their layouts, pair limits, scratch and staging bounds.
- After forward, charge its reported retained state plus RGB target and
  pixel-gradient allocations before loss. Release the RGB target before
  backward; deduct the saved state, request, model, accumulated gradients
  and live pixel gradients from the backward allowance. Backward retains
  its existing raster/parameter-stage preflights.
- GPU operation allowance subtracts already live context resources from the
  plan's total device budget. Per-buffer/storage/dispatch device limits
  remain checked by the render/GPU owners; a total byte budget is a separate
  constraint.
- Per-frame scratch is released before Adam. Reserve candidate parameters
  and both candidate moment arrays before its transactional update. No
  model or moment mutation occurs on earlier errors. Summed gradient
  metadata now uses its own Vec capacity and correct full-source indices;
  validate the output before update. Reject a non-finite aggregate loss
  before committing Adam.

No plan/checkpoint schema or digest is changed by this repair. It does not
repair the separate legacy-plan compatibility regression from the earlier
consumer-ledger change.

## Verification and remaining work

`crates/spirula-train/tests/gpu_step_budget.rs` uses an actual opened GPU and
checks rejection before additional GPU allocations, unchanged parameters and
moments, and successful retry after restoring budget. It also checks spare
parameter capacity, cancellation and malformed RGB8 payloads. Set
`SPIRULA_REQUIRE_RENDER_GPU=1` to prohibit GPU skips.

Schema-3 admission now uses allocation-free owner bounds and separate
per-buffer negotiation. S01.3 still needs correct reference initialization/
preallocation counts, remaining host owners and growth/snapshot lifetimes. Constructor-time model allocation and the CPU
reference step are outside this repair. Passing these runtime regressions
does not prove complete training memory admission or the final PSNR/time gate.

2026-11-01 verification on macOS / Apple M5 Max / Metal:

- Required-GPU `gpu_step_budget`: 4/4; worker integration: 14/14.
- With `SPIRULA_REFERENCE_REPO` pointing to the clean pinned checkout and
  `SPIRULA_REQUIRE_RENDER_GPU=1`, `cargo run -p spirula-xtask -- verify`:
  **8/8 passed, 111.0 seconds**. Fixture, documentation, policy, reference,
  fmt/check, workspace tests, clippy and diff checks passed.

P5-F02 remains current. No PSNR or complete-training timing claim follows
from this result.
