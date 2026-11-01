# S02.1 prepared dataset identity and verified training input

P5-F02 remains current. The existing RGB8 training entry and its checkpoint
resume entry now consume `spirula_io::PreparedDataset`, rather than using an
absolute directory as dataset identity. This closes the RGB8 content-binding
slice; S02.1/S02.2/S02.3 and full strategy parity remain open.

## Ownership and reference scope

`PreparedDataset` owns shared, read-only parsed metadata plus one private
`{encoded_len, SHA-256}` record per frame. Its existing v1 digest binds format,
cameras, poses, observations, splits, transforms, points/tracks, and every
referenced image's bytes. Absolute root and image paths are excluded. Names
and frame ordering remain semantic. Moving an unchanged dataset preserves its
identity; changing a camera, split, transform, point or image changes it.
The v1 hashing algorithm and byte encoding are preserved.

Pinned reference `9a24f099` loads image paths in
`src/data/DataManager.cpp:447–518`; it also supports richer dtype, orientation,
alpha/background and auxiliary-supervision paths. This slice adds an integrity
boundary for Rust's existing RGB8 path; it does not assert reference pixel
parity. Reference disk-cache completion order and Rust ordered consumption
remain separate as recorded in [sampling evidence](sampling-order-evidence.md).
No reference source or production runtime dependency changes.

## Read, verify, decode

Preparation opens each image once, obtains size/type from that handle, rejects
non-regular files or files above the existing 64 MiB encoded limit, then hashes
in 64 KiB chunks. Short reads, growth beyond the initial length, and read errors
return typed errors. Cancellation is checked per chunk and inside long
observation, split and track loops. Metadata floats must be finite, frame
sizes obey the existing pixel cap, and split indices must be in range.
This is not complete camera/association/preprocessing validation.

`BoundedDatasetLoader::new_prepared` shares the scene and immutable image
records. On a cache miss it reads a bounded owned buffer, checks length and
hash, and decodes **that same buffer** with the existing hinted decoder. There
is no second path read between verification and decode. The verified header
must match reserved frame dimensions before pixel decode. Uppercase TGA hints
are normalized. Changed content yields `IntegrityMismatch` before decode;
repair/retry succeeds only when the original prepared bytes are restored, or
when a new preparation/plan is explicitly created. Failure and cancellation
do not commit the sampler. Cached original RGB8 remains consistent with the
prepared identity even if the file later changes; a new cache miss verifies it.
Preparation is an observation plus later verification, not a filesystem lock
or an on-disk immutable snapshot.

`TrainingWorker::new_prepared` checks the plan's dataset ID before starting
loader threads. `run_gpu_dataset` and `run_gpu_dataset_from_checkpoint` prepare
input, bind the content digest in `DatasetSummary.dataset_id`, and move it into
the worker without cloning the full parsed scene. Application/CLI/UI already
share these training entries, so their early probes use this boundary too.

## Budget and compatibility boundaries

For prepared frame `i`, queued/decoding reservation is:

```text
encoded_len[i] + max(width[i] * height[i] * 3, 65536)
```

This covers the encoded payload with either read scratch or RGB8 output.
Packed cache bytes remain independently capped. The retained frame-record
Vec capacity is included in the worker's payload bound. Constructor preflight
rejects a train frame that cannot fit before spawning workers; all task
reservations are released on success/failure/cancel. Preparation uses one
64 KiB scratch buffer and fallible preallocation of fixed-size frame records.
Decoder internal allocations, parsed metadata/plan storage, allocator/thread
stacks and total process RSS are not covered by these payload caps. Complete
input/init/SH/growth/snapshot lifecycle admission remains S01.3.

Existing `BoundedDatasetLoader::new`, `TrainingWorker::new`, and
`PreparedDataset::into_dataset` remain available. Historical plan/checkpoint
bytes and digests are not rewritten. The early directory-based resume entry
cannot silently adopt the new content digest: retain the original plan and
use its matching lower-level worker/checkpoint APIs for old snapshots, as in
[historical compatibility](train-plan-compatibility.md). Automatic legacy CLI
migration remains open. `into_dataset` requires unique scene ownership.

Masks/depth/normals, preprocessing/warp slots, HDR/dtype/transfer semantics,
source-file-to-parser snapshot consistency, and complete association checks
remain unbound or unverified here. This slice does not complete S02 or final
training quality, time, full-state resume or the UI model viewport.

## Evidence and unresolved numerical result

2026-11-02, macOS / Apple M5 Max / Metal:

- An external caller ran the unmodified base and this implementation on the
  same tiny dataset. Both produced v1 digest
  `810e7bb9846258b130ff43e85edaa52c782eb6084265c62d957717753e53077f`.
- `prepared_dataset`: **11/11**; `bounded_loader`: **6/6**. Real copied image
  paths, metadata/image mutations, same-size corrupt bytes, cached originals,
  length/cap boundaries, retry, cancel, invalid metadata, verified-header
  dimension rejection before pixel decode, and TGA are covered.
- `prepared_training`: **3/3**, with required actual GPU. The four-source
  nondegenerate anisotropic scene trains one step, saves, moves its images,
  resumes to step two and matches direct continuation within the preselected
  `1e-5` absolute parameter tolerance (observed max `5.96e-10`). Sampler/plan
  identity match; changed image/pose are rejected. The production fresh-run
  entry is also checked for the content-bound plan. Worker identity storage
  is charged; same-shape/different-scene input is rejected.
- Existing `worker`: **14/14** and `plan_compatibility`: **8/8** with required
  GPU. These are input-slice proofs, not reference optimizer parity.

The first continuation experiment used the current default **isotropic**
seeds. It failed the same `1e-5` tolerance: separate two-step fresh runs versus
resume differed by `7.89e-4`; continuation from the exact same step-one model
versus its saved/reloaded continuation differed by `6.66e-4`. The cause is
unlocalized; GPU reduction order, numeric conditioning and checkpoint
round-trip remain hypotheses. No production math, tolerance or final goal was
changed. The passing anisotropic case isolates input/resume plumbing and does
not close default-seed trajectory equivalence. S18/P5-F05 and the complete
training gate must retain this default-case failure. The subsequent
[controlled update audit](isotropic-update-evidence.md) reproduced it without
serialization and localized the f32 near-zero VJP → host Adam amplification;
full reference-equivalent handling remains open.

Final required-GPU workspace gate:

```sh
SPIRULA_REFERENCE_REPO=<clean pinned reference checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

**8/8 passed in 106.0 seconds**, including the final 11 IO identity cases,
three prepared-training cases, fixtures/docs/policy/reference, fmt/check,
workspace tests, clippy and diff. Documentation check: 75 features, 73 files,
399 links, 26 error codes. The original reference checkout passed its baseline
check. An earlier full run stopped on Clippy's large-enum check; boxing the
legacy parsed-input variant resolved it. No GPU skips count as this evidence.
