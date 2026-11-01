# TrainPlan format preservation (P5-F02 / S01 prerequisite)

The S01 consumer-ledger and memory changes reused schema 1 with incompatible
payloads and validation rules. Real output from the pre-S01 writer failed the
current reader with `IntegrityMismatch: resolved device budget does not match
the plan`. Rebuilding a ledger or defaulting `resolved.max_steps` changes its
canonical digest and cannot repair an existing checkpoint association.

## Reader and writer contract

New plans use **schema 3** ([owner-based step memory](owner-memory-admission.md)), retaining `sha256-canonical-json-v1`. The codec
recognizes three historical schema-1 writer families and schema 2, covered by
[actual writer fixtures](../../tools/train-plan-compat/README.md):

| Family | Layout and validation |
|---|---|
| Pre-S01 | Neither ledger nor resolved max_steps; frozen original host/device estimates; historical max_steps determines termination |
| Initial S01 | Both ledger and resolved max_steps; original memory estimates; independent termination/LR horizons |
| Later S01 | Both strategy fields; later memory estimator; independent horizons |
| Schema 2 | Versioned writer introduced by the compatibility repair; same historical memory estimator |
| Schema 3 (current) | Explicit existing-SH0-step payload scope, real f64 layouts and render owner stage/per-buffer limits; archived before initialized model admission changes |

The private decoded format controls serialization and validation. An old plan
keeps its original schema, field presence, config, horizons, memory formula and
digest. `to_json()` returns the same canonical text produced by its writer.
The private format prevents public field edits from silently switching payload
families. An incomplete strategy layout or malformed present max_steps is
rejected; it cannot fall back to an older default. Unknown versions fail.

The historical estimates are compatibility rules, not corrected memory bounds.
`memory_breakdown()` reports `UnsupportedVersion` for families that only had
the original aggregate estimator. Existing step-level runtime preflights still
apply. The schema-1/schema-2 estimator remains frozen for old payloads only; new
schema-3 planning uses the explicit existing-step scope. Format preservation
does not make a historical estimate correct. Future
semantic payload/budget changes need a new version rather than changing these
historical contracts in place.

## Explicit re-admission and checkpoint identity

`TrainPlan::is_legacy()` exposes the historical status.
`TrainPlan::re_admit(live_gpu_snapshot)` verifies the stored plan and resolves
its already-effective config against current rules and a real GPU snapshot.
It preserves retained extensions and the originating preset label without
applying the preset again. A synthetic host-test snapshot is rejected.

Re-admission creates a **new plan and digest**. It never mutates the old plan,
checkpoint or sampler. For the earliest writer, a config with
`num_iterations=100,max_steps=3` retains three termination steps when read;
explicit current re-admission gives 100 termination steps and an LR horizon
of three. This behavior change must not be disguised as a no-op load.

`TrainingCheckpoint::load(path, historical_plan, cancel)` reads its matching
original checkpoint, including nonzero Adam moments and sampler cursor;
save/reload retains that identity. The same checkpoint rejects a new plan's
digest. No automated checkpoint rebinding is added. The early CLI resume path
reconstructs a plan from config and has no saved-plan selector; resuming these
historical artifacts through that CLI remains outside this repair. The public
plan/worker/checkpoint APIs accept the original plan. Full reference resume is
still pending under S18/P5-F05.

Rollback is additive: no existing file is rewritten and old schema-1 bytes
remain intact. Older binaries cannot read newly written schema 3; do not
downgrade its version tag or relabel its checkpoint. Keep the old plan and its
matching checkpoint when rollback is required.

## Evidence

The historical writer tool exports exact commits, invokes their real resolver,
performs one Adam update, then writes checkpoints with sampler cursor one.
There are ten plan/checkpoint pairs across five writer revisions. Tests cover
exact canonical bytes/digests, stop/LR horizons, moments and sampler round-trip,
malformed layout/version/max_steps, public-format mutations, unsupported legacy
breakdown and explicit real-GPU re-admission without checkpoint relabeling.

This slice does not advance P5-F02 or establish training strategy, final PSNR,
wall-time, initialization, memory-plan correctness or full checkpoint resume.

2026-11-02 verification on macOS / Apple M5 Max / Metal:

- Fresh `git archive` regeneration of all three writer families matched all
  twelve plan/checkpoint files byte for byte.
- With `SPIRULA_REFERENCE_REPO` pointing to the clean pinned reference and
  `SPIRULA_REQUIRE_RENDER_GPU=1`, `cargo run -p spirula-xtask -- verify`:
  **8/8 passed in 111.8 seconds**, including the seven compatibility cases
  present at that point, fixtures/docs/policy/reference, fmt/check, workspace
  tests, clippy and diff.
- The additional worker-resume regression then brought
  `SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-train --test plan_compatibility`
  to **8/8 passed**. It restores each historical worker from Adam step one,
  performs a real CPU training update to step two, and checks original stop
  and LR horizons, moments and sampler continuation. The required-GPU test
  in that suite performs real device re-admission without allocations.

The subsequent [initialized model contract](initialized-model.md) adds actual
schema-3 writer/checkpoint fixtures from `0cfb101`, including CPU worker
continuation and live GPU re-admission. The writer is still schema 3; this
addition freezes its current bytes before any future initialized-count/capacity
formula change. It does not make schema 3 use the new native model.
