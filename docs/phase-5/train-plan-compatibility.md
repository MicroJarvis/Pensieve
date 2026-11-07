# TrainPlan format preservation (P5-F02 / S01 prerequisite)

The S01 consumer-ledger and memory changes reused schema 1 with incompatible
payloads and validation rules. Real output from the pre-S01 writer failed the
current reader with `IntegrityMismatch: resolved device budget does not match
the plan`. Rebuilding a ledger or defaulting `resolved.max_steps` changes its
canonical digest and cannot repair an existing checkpoint association.

## Reader and writer contract

New plans use **schema 6** ([owner-based step memory](owner-memory-admission.md)), retaining `sha256-canonical-json-v1`. The codec
recognizes three historical schema-1 writer families and schema 2/3/4/5, covered by
[actual writer fixtures](../../tools/train-plan-compat/README.md) for families
through schema 4, plus an in-tree schema-5 reader round-trip:

| Family | Layout and validation |
|---|---|
| Pre-S01 | Neither ledger nor resolved max_steps; frozen original host/device estimates; historical max_steps determines termination |
| Initial S01 | Both ledger and resolved max_steps; original memory estimates; independent termination/LR horizons |
| Later S01 | Both strategy fields; later memory estimator; independent horizons |
| Schema 2 | Versioned writer introduced by the compatibility repair; same historical memory estimator |
| Schema 3 | Frozen `0cfb101` SH0 estimator, including historical 64-bit layouts and shader lengths; `existing-sh0-step-payload-v1` |
| Schema 4 | `existing-sh0-configured-loss-snapshot-v2`; original configured host-loss/snapshot estimator and ledger, CPU-loss execution |
| Schema 5 | `existing-sh0-gpu-loss-snapshot-v3`; GPU loss graph peak/largest buffer and default step loss/LR consumers; no `native_init`. Frozen from the real `aa87329` writer under `fixtures/train-plan/gpu-loss-v5/` |
| Schema 6 (current) | `existing-sh0-gpu-loss-native-init-v4`; keeps the schema-5 step estimator and independently signs native initialization peak/retained layout facts. Default resolve still gates only the legacy step host peak; the opt-in native owner checks plan+caller host limits before large allocation |

The private decoded format controls serialization and validation. An old plan
keeps its original schema, field presence, config, horizons, memory formula and
digest. `to_json()` returns the same canonical text produced by its writer.
The private format prevents public field edits from silently switching payload
families. An incomplete strategy layout or malformed present max_steps is
rejected; it cannot fall back to an older default. Unknown versions fail.

The historical estimates are compatibility rules, not corrected memory bounds.
`memory_breakdown()` reports `UnsupportedVersion` for families that only had
the original aggregate estimator. Existing step-level runtime preflights still
apply. The schema-1/schema-2/schema-3/4/5 estimators remain frozen for old
payloads only; new schema-6 planning keeps the existing-step scope and adds
signed native-init facts. Format preservation does not make a historical
estimate correct. Future semantic payload/budget changes need a new version
rather than changing these historical contracts in place.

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
remain intact. Older binaries cannot read newly written schema 6; do not
downgrade its version tag or relabel its checkpoint. Keep the old plan and its
matching checkpoint when rollback is required.

## Evidence

The historical writer tool exports exact commits, invokes their real resolver,
performs one Adam update, then writes checkpoints with sampler cursor one.
There are twelve plan/checkpoint pairs plus an exact-host plan and seven memory
breakdowns across six writer revisions. Tests cover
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
continuation and live GPU re-admission. The current writer is schema 6; schema
3/4/5 remain historical readers. It does not make the default worker use the
new native model.

2026-11-06: archived schema-3 exact-host output reproduced a reader regression:
600,998 bytes had become insufficient under the silently expanded estimator.
The new exact-host fixture is generated by the real `0cfb101` resolver. Its
canonical bytes and digest remain unchanged. Seven additional archived-writer
shapes cover zero/one/many sources, odd and wide images, multiple batch frames
and the pair cap; every breakdown field is compared against frozen validation.
Shader lengths and host layouts are literal historical facts in that reader,
so later renderer struct/shader changes cannot alter its estimates. A readable
old plan can still fail current runtime preflights; preserved reading is not
current admission. New schema-4 planning rejects the same insufficient budget.
Explicit re-admission requires a sufficient budget and creates a new digest.

The subsequent [default worker GPU-loss integration](worker-gpu-loss.md) archives
the real schema-4 writer at `bf929b1`, including nonzero moments and sampler
cursor. Schema 4 retains its original host-loss budget and CPU-loss execution;
schema 5 adds GPU loss scratch, largest-buffer admission and the actual
configured loss/LR consumers in its ledger. Schema 6 keeps that step host peak
and independently signs native initialization peak/retained facts for the
opt-in owner path. Host step-budget fields are unchanged by native retained.
Old schema-4/5 plans/checkpoints preserve their original bytes and identity.
