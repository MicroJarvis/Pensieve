# P0-F05: runtime contracts

This document freezes the contracts that later crates implement. It is the
authority for error codes, commands, events, session state, cancellation, the
GPU/shader boundary and format versioning. The reference behavior it preserves
is recorded in [subsystem-inventory.md](subsystem-inventory.md); intentional
divergences are listed in section 9.

The contracts are language-neutral here. P1-F01 (errors), P1-F03
(cancellation/progress), P1-F07 (application owner), P2-F05 (GPU errors),
P5-F01 (training worker) and P6-F01 (full application integration) implement
them in Rust. A contract change requires
updating this document, the capability matrix and the affected implementation
in the same feature. The 2026-10-25 planning revision clarifies prospective
event delivery, GPU wrappers and full-resume semantics before these services
exist; P1-F01/P1-F03 primitives and persisted formats are unchanged. See
[development gates](../development-gates.md).

## 1. Error model

### 1.1 Stable fields

Every error crossing a public API or an event boundary has:

| field | type | stability |
|---|---|---|
| `code` | `SP-<AREA>-<NNN>` | stable, never reused |
| `category` | enum | stable |
| `message` | string | human-readable, **not** machine-parsed |
| `context` | string map | stable keys, optional values |
| `retryable` | bool | stable per code unless an operation refines it |
| `user_action` | enum, optional | stable |
| `source` | error chain, local only | not serialized across the event boundary |

Stable context keys: `path`, `format`, `field`, `expected`, `actual`, `line`,
`step`, `device`, `resource`, `checkpoint`, `command`, `codec`. Context values
are strings; structured consumers must use `code` and the catalog, not parse
`message`.

### 1.2 Categories and codes

The catalog is append-only. A code keeps its meaning forever; a new condition
gets a new number. `SP-INT-001` is the catch-all for a violated internal
invariant or a panic caught at a worker boundary.

| code | category | retryable | meaning |
|---|---|---|---|
| `SP-INP-001` | input | no | invalid argument, option or value |
| `SP-INP-002` | input | no | unknown CLI flag or command |
| `SP-INP-003` | input | no | value outside the accepted range / choices |
| `SP-INP-004` | input | no | recognized but not implemented option |
| `SP-IO-001` | not_found | no | file or directory does not exist |
| `SP-IO-002` | permission | no | permission denied |
| `SP-IO-003` | io | yes | read failed (transient I/O) |
| `SP-IO-004` | io | yes | write failed (transient I/O) |
| `SP-IO-005` | data_decode | yes | image/map could not be decoded |
| `SP-FMT-001` | unsupported | no | format is not supported |
| `SP-FMT-002` | invalid_data | no | malformed record/field |
| `SP-FMT-003` | unsupported | no | unsupported schema/format version |
| `SP-FMT-004` | invalid_data | no | checksum/integrity mismatch |
| `SP-SESS-001` | conflict | no | command is invalid in the current state |
| `SP-SESS-002` | conflict | no | session is not ready for the command |
| `SP-SESS-003` | conflict | yes | a mutating command is already in flight |
| `SP-CAN-001` | canceled | no | cooperative cancellation completed |
| `SP-GPU-001` | gpu_unavailable | no | no adapter satisfies the request |
| `SP-GPU-002` | gpu_device_lost | no | device lost or stalled; recreate required |
| `SP-GPU-003` | gpu_submit | yes | submission or wait failed |
| `SP-GPU-004` | resource | no | device allocation failed |
| `SP-GPU-005` | unsupported | no | shader compile or pipeline layout failed |
| `SP-CKPT-001` | unsupported | no | checkpoint is not resumable (inference-only) |
| `SP-CKPT-002` | invalid_data | no | checkpoint is corrupt |
| `SP-CKPT-003` | invalid_data | no | checkpoint is incomplete (partial write) |
| `SP-INT-001` | internal | no | invariant violation / caught panic |

### 1.3 Exit codes and text

Preserve the reference exit codes:

| outcome | exit |
|---|---|
| success | 0 |
| any non-canceled failure | 1 |
| usage/invalid input before a session exists | 2 |
| cooperative cancellation / SIGINT | 130 |

The CLI writes exactly one physical line to stderr for a failure:

```text
error: <message>
```

and, when `SPIRULA_ERROR_CODES=1`, appends the stable code:

```text
error: <message> (code: SP-GPU-002)
```

The `error:` prefix and exit code are the compatibility contract; the message
may improve. `cli_stderr_line` escapes LF, CR, VT (U+000B), FF (U+000C),
NEL (U+0085), U+2028 and U+2029 inside that line as `\n`, `\r`, `\v`, `\f`,
`\u0085`, `\u2028` and `\u2029`. The stored `message` is unchanged. The UI
displays `message` and offers the code
for copying. In
structured/event form the same error serializes as:

```json
{"code": "SP-IO-005", "category": "data_decode", "message": "...",
 "retryable": true, "context": {"path": "...", "format": "png"}}
```

`source` chains are logged locally and never serialized.

### 1.4 P1-F01 binding decisions

`spirula-core` implements this section. These choices fill details the catalog
left open; they do not add or renumber codes.

- `user_action` had no members. The closed set is `correct_input`,
  `check_permissions`, `retry`, `recreate_device`, `use_complete_checkpoint`
  and `report_defect`. Variants are append-only. `ErrorCode::suggested_user_action`
  returns one only when the catalog meaning implies it (`SP-INP-001`
  through `SP-INP-004`, `SP-IO-002`, the five retryable codes, `SP-GPU-002`,
  `SP-CKPT-002`, `SP-CKPT-003`, `SP-INT-001`). Other codes suggest nothing. The field is
  omitted from event JSON unless a caller sets it.
- `retryable` on an error starts at the catalog value. `with_retryable`
  refines that one error and does not change `ErrorCode::retryable`.
- `message` must contain non-whitespace text. Empty messages are rejected.
  `Display` uses `message` unchanged and does not embed the code. The CLI
  line also omits the code unless the code form below is requested.
- `cli_stderr_line` returns exactly one physical line in both `show_code`
  modes. LF, CR, VT (U+000B), FF (U+000C), NEL (U+0085), U+2028 and U+2029
  are escaped as `\n`, `\r`, `\v`, `\f`, `\u0085`, `\u2028` and `\u2029`.
  This is a display encoding: a message that already contains those backslash
  sequences is unchanged and therefore indistinguishable on the CLI line.
  `message()`, `Display` and event JSON keep the original characters. JSON
  string escaping is unchanged: VT and FF stay `\u000b` and `\u000c`, and
  U+2028 and U+2029 stay raw.
- Context accepts only the twelve stable keys. A second insert of the same
  key fails. Values are opaque strings, including empty. Event JSON emits
  present keys in the key order listed in section 1.1, not insertion order.
- `source` is a local `std::error::Error` chain. Event JSON never includes it.
- Event JSON fields, in order, are `code`, `category`, `message`, `retryable`,
  `context`, then optional `user_action`.
- Core does not read `SPIRULA_ERROR_CODES`. `cli_stderr_line(show_code)`
  formats the stderr contract; the CLI adapter owns the environment variable.
- Exit `2` applies to category `input` only when no session exists yet.
  Category `canceled` (`SP-CAN-001`) uses exit `130` at either stage. Every
  other failure uses exit `1`. Exit `0` is success and is not an error value.
  SIGINT shares exit `130` but is not itself a catalog code.

## 2. Commands

One session owns all business state. UI and CLI submit commands and render
events; neither mutates session state directly.

```text
CommandId(u64)
Command {
  id: CommandId,
  issued_at_ms: u64,
  payload: CommandPayload,
}

CommandPayload =
    LoadDataset { path, format_hint, options }
  | StartTraining { config, resume_from: Option<PathBuf> }
  | Pause
  | Resume
  | Stop { save: bool }
  | Save { label: Option<String> }
  | Evaluate
  | Export { target, options }
  | Shutdown
```

Rules:

- normal commands enter through one bounded channel; the application session
  is the only writer of its state. Stop/Shutdown also signal an independent
  idempotent control mailbox/cancel token so a full work queue cannot prevent
  cancellation; the owner still records admission and terminal outcomes;
- an accepted command returns `CommandAccepted { id }`, a rejected one returns
  `CommandRejected { id, error }`; the caller never blocks on the work itself;
- at most one mutating command is in flight; a second one is rejected as
  `SP-SESS-003` (or coalesced for `Stop`/`Shutdown`, see section 5);
- UI and CLI share the same payloads and semantics; CLI-only presentation
  (tables, colors) is outside the command.

## 3. Events

```text
EventEnvelope {
  event_version: 1,
  session_id: SessionId,
  run_id: Option<RunId>,    // active operation generation; absent for session events
  seq: u64,                 // source order; delivered streams may have gaps
  command_id: Option<CommandId>,
  monotonic_ms: u64,        // display only
  event: Event,
}

Event =
    StateChanged { from, to, reason }
  | DatasetLoaded { summary }
  | TrainingStarted { config_digest }
  | Progress { step, total_steps, splats, elapsed_ms, eta_ms, metrics }
  | Log { level, message }
  | Warning { error }
  | CheckpointSaved { step, path, resumable }
  | EvaluationFinished { metrics_json, metrics }
  | ExportFinished { path }
  | CommandAccepted { command }
  | CommandRejected { command, error }
  | Completed { outcome }
  | ShutdownComplete
```

Ordering and delivery guarantees (implemented first in P1-F07):

- the single application publisher assigns strictly increasing `seq` before
  coalescing/fanout. Delivered streams may have gaps due to dropped progress/log
  or an expired replay window; sequence numbers are never reused. Consumers
  also validate session/run identity to reject stale worker updates;
- every accepted command produces exactly one canonical terminal event with
  its `command_id` (`Completed`, `ShutdownComplete`, or a command-specific
  terminal event). `Failed` is a `RunOutcome`, not a separate Event variant;
- state/warning/command/terminal events enter a bounded control history before
  subscriber notification. History capacity, byte limits and retention policy
  are explicit; slow subscribers do not pin it or block the worker. A cursor
  older than retained history receives an explicit resync-required response,
  latest snapshot and retained terminal outcomes, never a fabricated complete
  history. Querying an expired command result reports expiration explicitly;
- snapshots carry the latest source `seq`, current state, active command/run,
  last outcome and drop counters. Subscribe/replay and snapshot cursors use a
  common boundary, so reconnect cannot apply older state over newer state;
- `Progress` and `Log` are latest-wins with bounded item/byte sizes. The
  publisher provides at least one heartbeat per second while active and
  publishes final progress before completion; delivery to a slow UI can
  coalesce these. Drops update counters and coalesce one warning summary;
- GPU/CPU workers publish replaceable progress snapshots and one terminal
  result per active operation through a separate result mailbox. They never
  await a subscriber or log sink. Application notification/log tasks handle
  bounded fanout, bounded in-memory tails and rotated disk diagnostics;
  logging failure has a declared warning/failure policy, not unbounded growth;
- Stop/Shutdown and terminal publication remain responsive when normal command,
  progress and subscriber queues are full. Test this with stalled consumers;
- `ShutdownComplete` is the last canonical event, after which notification
  channels close. Retained snapshots/history remain queryable until the
  application service is dropped.

No existing event-envelope consumer is implemented. `event_version` stays 1
for its first implementation; after publication, changing delivery semantics
requires a documented compatibility review as well as field versioning.

`RunOutcome`:

```text
Completed { step }
Canceled  { step, reason: User | Shutdown | Timeout | Superseded, saved_checkpoint: Option<String> }
Failed    { error }
```

## 4. Session state machine

The transition table below is the authoritative model. The normal path is
`Idle -> Loading -> Ready -> Preparing -> Training`, with `Paused` as a
training sub-loop, `Stopping -> Saving -> Ready` for a saved stop, and
`Evaluating` reachable from `Ready` or from a clean `Training`/`Paused` run.
`Failed` is reachable from every working state.

State set: `Closed`, `Idle`, `Loading`, `Ready`, `Preparing`, `Training`,
`Paused`, `Stopping`, `Saving`, `Evaluating`, `Failed`.

Allowed transitions and commands:

| from | command | to | notes |
|---|---|---|---|
| Closed | init | Idle | one session per application instance |
| Idle | LoadDataset | Loading | dataset path required |
| Loading | cancel | Idle | no partial dataset is published |
| Loading | completion | Ready | emits `DatasetLoaded` |
| Loading | error | Failed | typed error, retryable per code |
| Ready | LoadDataset | Loading | replaces the current dataset after validation |
| Ready | StartTraining | Preparing | config validated first |
| Ready | Evaluate | Evaluating | requires a loaded run/model |
| Preparing | cancel | Ready | session remains usable |
| Preparing | error | Failed | |
| Preparing | completion | Training | emits `TrainingStarted` |
| Training | Pause | Paused | takes effect at the next step boundary |
| Paused | Resume | Training | |
| Training/Paused | Stop{save} | Stopping | save=true -> Saving, else Ready |
| Stopping | save done | Saving -> Ready | checkpoint event before state change |
| Stopping | save failed | Failed | previous checkpoint stays intact |
| Training | Evaluate | Evaluating | only after a clean run or paused |
| Evaluating | completion | Ready | metrics event first |
| Failed | LoadDataset | Loading | recovery from a load failure |
| Failed | reset | Idle | clears the error |
| any | Shutdown | Closed | cooperative; emits `ShutdownComplete` |

Rules:

- a command invalid in the current state is rejected with `SP-SESS-001` and
  does not change state;
- `Pause` while `Paused`, `Resume` while `Training`, and repeated `Stop` are
  accepted no-ops (no duplicate state events);
- `Shutdown` is idempotent; it requests cancellation, performs the configured
  final save, then closes;
- a state transition emits exactly one `StateChanged`; command rejection is
  `CommandRejected`, not a state change;
- failures are terminal for the active command but not for the session: the
  last complete checkpoint and dataset remain usable in `Ready`/`Failed`.

## 5. Cancellation

```text
CancelToken::request(reason)   // idempotent
CancelToken::is_cancelled() -> bool
CancelToken::check() -> Result<(), Error>   // SP-CAN-001
CancelReason = User | Shutdown | Timeout | Superseded
```

- cancellation is cooperative and observed at declared checkpoints:
  dataset file/chunk boundary, per-image decode, per-checkpoint entry,
  per training step and at least every 250 ms inside long GPU/CPU loops,
  per exported frame, and per model/download chunk;
- in-flight GPU submissions are not torn down mid-flight: finish or wait, then
  release resources in the documented order;
- `request` is idempotent; a second request does not change the reason or
  emit a second `CancelRequested`;
- cancellation is not an error: the terminal outcome is
  `Completed { outcome: Canceled { .. } }`, not `Failed`;
- save-on-cancel defaults to true for training (the reference saves a final
  checkpoint on SIGINT). If the save succeeds, the outcome names the
  checkpoint; if it fails, the run is still `Canceled` with a `Warning` and
  the previous checkpoint remains intact;
- CLI SIGINT requests `CancelReason::User`, waits for the terminal event, and
  exits 130. A second SIGINT restores the default disposition (reference
  behavior);
- a timeout is a `Canceled { reason: Timeout }`, not a retryable I/O error;
- shutdown from any state requests cancellation and waits for
  `ShutdownComplete` or a bounded drain deadline, whichever comes first.

### 5.1 P1-F03 binding decisions

`spirula-core` implements the token and the progress/terminal payloads.
Session loops/channels start in P1-F07, CLI SIGINT in P1-F09, and checkpoint
files in P5-F05. Details
are in [../phase-1/cancellation.md](../phase-1/cancellation.md).

- The token is cloneable and shared. One atomic word stores the first
  `CancelReason`, so a canceled observation includes that reason. Repeated
  `request` calls do nothing. `check` returns `SP-CAN-001` with context
  `actual` set to `user`, `shutdown`, `timeout`, or `superseded`.
- `total_steps` may be absent. That means the total is indeterminate.
  `Some(0)` is an empty total. A known total requires `step <= total`
  (`SP-INP-003`). Metric names are unique and non-blank (`SP-INP-001`);
  metric values are finite (`SP-INP-003`).
- A terminal outcome is `Completed`, `Canceled`, or `Failed`. `Canceled`
  keeps `Superseded`. The checkpoint path is a string. `Failed` keeps the
  event-visible error, including context, retryable override, and user
  action; `source` stays local. `Failed` with `SP-CAN-001` is `SP-INP-001`
  and does not close publication. Closure is checked before payload
  validation, so a late or duplicate publication returns `SP-SESS-001`
  even when the payload is malformed. That includes progress whose `step`
  exceeds `total_steps` and a second `Canceled` with a blank checkpoint.
  The first outcome stays.

## 6. GPU boundary

### 6.1 Ownership

- `spirula-gpu` is the only crate that names `wgpu` types in public APIs.
  `spirula-render` and `spirula-train` use opaque handles
  (`DeviceHandle`, `BufferHandle`, `TextureHandle`, `PipelineHandle`,
  `SubmissionHandle`) and value types (layouts, usage flags, labels). These are
  narrow typed wrappers proven by P2-F03/P2-F04 and P4-F02, not a parallel
  general-purpose wgpu API. Resource identity includes context/generation;
  cross-context and stale-generation use is rejected before submission;
- a session owns one GPU context; no global device singleton (reference
  deviation). Context creation happens in the session worker, never on the UI
  thread;
- GPU work is submitted through the context; readback and sync are explicit.
  Synchronous projection requires an empty unsubmitted queue, preserving other
  pending owners. After a wait timeout the context owner can explicitly call
  `wait_retained_submissions(total_timeout)` to reap all accepted work without
  submitting or clearing pending commands; deadlines retain unfinished work,
  and lost/post-submit scope failures keep their typed error identity;
- the UI never creates, uploads, or reads GPU resources. P6-F07 (已完成)
  validates Slint presentation via application-owned `PresentedFrame` host
  values (AD-P6-F07-01: application may call `spirula-gpu` to produce frames;
  UI and core never name `wgpu`). Shared-texture into Slint is unavailable in
  this tip → explicit readback → host copy → Slint `Image` upload; per-frame
  copy bytes, sync labels (`submit`/`wait`/`map`/`set-image`), and host
  produce→deliver latency are recorded. Process-wide CPU total peak was not
  measured. Software rendering notifier may remain unverified when
  `Unsupported`; CUA-visible software draw is separate evidence. Software
  renderer paint ≠ wgpu surface present (Phase 2 exit stays open). Binding:
  [phase-6/presentation-path.md](../phase-6/presentation-path.md). Any further
  boundary change must update this contract and architecture together.

### 6.2 Resource labels and lifetime

Label format: `spirula:<domain>:<kind>:<name>`, lowercase kebab, for example
`spirula:render:buffer:splat-means`, `spirula:train:texture:gt-rgb`,
`spirula:gpu:pipeline:rasterize-fwd`.

Every buffer/texture/pipeline creation carries a label. Diagnostics events and
errors include the label and operation (`create`, `upload`, `dispatch`,
`readback`, `destroy`). Lifetime rules:

- resources are created and destroyed in a defined order; a context records
  live resources in debug builds;
- dropping a handle releases the resource after outstanding submissions
  complete; no use-after-free is possible by construction;
- C08 training can lease whole working buffers inside a bounded reuse scope.
  The ledger issues a fresh handle and checks the requested range independently
  of allocation capacity. It may retain an allocation in the same generation
  once the last handle and pending or submitted work release it. The recording
  budget admits rounded work capacity and exact transfer staging. Resident
  growth can prepare work capacity by role before publishing the new model.
  Idle capacity counts toward current and peak bytes and can be evicted before admission;
  see [C08](../phase-5/c08-gpu-memory-lifetimes.md);
- C09 accounts packed training targets alongside the resident optimizer.
  Only the worker that owns the session and prepared dataset can retain or
  replace these targets. A target cache uses one context and generation.
  A slot can be updated only at a settled step boundary. Device loss
  releases target handles before the worker checks its resource ledger.
  Materializing the optimizer also releases target handles. `retained_optimizer_device_bytes`
  continues to report optimizer resources. See
  [C09](../phase-5/c09-bounded-input-cache.md);
- `engine reset` semantics become "drop the scene GPU resources and keep the
  device", with an explicit `close` for the context;
- a device-lost error does not allow further use of existing handles;
  recreation starts with a new generation. In-flight drops and resource
  sharing are tested rather than inferred from handle indirection;
- resource budgets include staging, in-flight work, sort/bin scratch, saved
  forward state and optimizer buffers. Reserve/check before allocation or
  growth and report requested/current/budget bytes. Accounted allocations and
  device-wide measured memory are separate metrics (P1-F08 onward).

### 6.3 Submission, synchronization and readback

- `submit` returns a `SubmissionHandle`; `wait` is explicit. No implicit
  device-wide synchronization on every operation;
- upload uses staging buffers and a recorded copy; readback uses a staging
  buffer with an explicit wait and map. In the C08 scope, buffer upload staging
  can be reused after completion, and buffer readback staging can be reused
  after completion and unmap or ticket abandonment. A map deadline preserves
  the ticket and its staging buffer for retry;
- buffer usage flags, alignment and size are part of the public request, not
  inferred silently;
- errors are wrapped in an error scope for the duration of a submission and
  mapped to `SP-GPU-003`/`SP-GPU-002`; out-of-memory is `SP-GPU-004` with the
  requested size, current usage and label;
- device loss marks the context lost, fails in-flight submissions with
  `SP-GPU-002`, and emits a diagnostic event. Automatic recreation and
  checkpoint reload are application-owner policy (P1-F07/P2-F02, completed
  with P5-F05), not hidden inside the backend;
- a stall watchdog (reference: 60 s) reports `SP-GPU-002` with the last
  submitted label.

### 6.4 Shader and pipeline contract

- GPU boundary proofs are WGSL under `crates/spirula-gpu/shaders/<name>.wgsl`;
  P4-F03/P4-F04 render algorithms live under
  `crates/spirula-render/shaders/<name>.wgsl`
  ([projection/tile](../phase-4/projection-tiles.md),
  [sort/raster](../phase-4/sort-raster.md)); compilation, pipeline cache,
  opaque bindings and dispatch remain in `spirula-gpu`. Admitted render
  families reuse the private v1 three-buffer ABI without exposing `wgpu*`;
- `native-loss-images` v3/layout1 provides `pack_rgb8` on the existing resident
  render bindings. The reference buffer starts with a 64-byte color header,
  followed by a 1,024-byte FP32 sRGB decode table when converting non-linear
  inputs, then tightly packed RGB8 padded to four bytes. The table stores the
  host decode for each possible byte. The GPU applies the gamut matrix and
  output transfer into the existing loss layout. The `pack` entry retains
  the FP32 input layout;
- P5-F02 projection-tiles v2/layout2 retains the same three binding kinds but
  expands projected output records from 16 to 17 words for normalized view radius.
  Its source input remains 16 words. Only matching shader/layout pairs v1/1 and
  v2/2 are admitted; project/scan/emit advance together. See
  [native view radii](../phase-5/native-view-radius.md) for semantics and bounds;
- planned P5-F02/P5-F03 loss/optimizer/refinement families are owned by
  `crates/spirula-train/shaders/<name>.wgsl`, as specified in the
  [3dgs strategy parity plan](../phase-5/spirula-3dgs-parity-plan.md).
  Each requires the same versioned header/layout, narrow family admission,
  CPU/reference golden, resource preflight and failure tests before use;
  this directory convention does not imply these kernels already exist;
- S06 [basic RGB/YUV loss](../phase-5/native-rgb-loss.md) now implements train-owned
  `native-rgb-loss` v1/layout1 `pixels` on uniform16 + input/output storage. Its
  parallel pixel objective/VJP currently reads back for host f64 reduction; it
  does not implement resident loss or other planned loss/optimizer families;
- each file starts with `// spirula-shader: <name> version: <n>`;
- P5-F02 [weighted donor sampling](../phase-5/gpu-weighted-sampling.md) implements
  train-owned `native-weighted-sample` v1/layout1 `keys|histogram|prefix|scatter`
  on the uniform16 + readonly/readwrite storage ABI. Only this family/version/
  layout/entry set is admitted; context/generation, alias/usage/range validation
  stays in GPU. Key generation and eight stable radix rounds execute on device;
  staged readback returns a draw without mutating the model. Budgets include all
  upload/readback staging and overlapping states; default refinement and full
  device-state migration remain future work;
- entry points and bind group layout are declared in a companion contract (the
  render or training interface), not discovered by string convention at runtime;
- uniform/storage structs use explicit alignment; layout version is a
  constant in the pipeline key;
- pipeline key =
  `(shader name, shader version, entry point, spec constants, bind layout version)`;
  changing any element creates a new pipeline and invalidates the cache entry;
- shader compilation failure is `SP-GPU-005` with file, line and compiler
  message; the pipeline is never created in a partially valid state;
- optional features (e.g. timestamp queries, f16) are negotiated through
  adapter limits/features; an unavailable feature yields `SP-GPU-001` or a
  documented fallback, never a silent assumption.

## 7. Versioning policy

| artifact | current | version field | compatibility rule |
|---|---|---|---|
| fixture manifest | 1 | `schema`, `version` | unknown version rejected with `SP-FMT-003` |
| fixture golden files | 1 | `schema`, `version` | same |
| `scene_transform.json` | 1 | `format`, `version` | additive fields allowed; unknown version rejected |
| run `config.json` | 1 | `schema_version` | missing stays legacy; unknown rejected with `SP-FMT-003`; see [../phase-1/config.md](../phase-1/config.md) |
| checkpoint `state.json` | 1 | `format_version` | must be validated on load from P3-F07 onward |
| splat PLY | none | property set is the identity | reader keeps the documented property order; writer may add a comment |
| event envelope | 1 | `event_version` | additive events/fields keep 1; removed/renamed fields bump |
| error catalog | 1 | this document | append-only codes; category changes are breaking |
| shader layout | 1 | file header + layout constant | bump invalidates pipeline cache |

Rules:

- a new persisted format has a required version field from its first write;
- additive fields keep the version; readers ignore unknown fields but preserve
  them when rewriting a file they did not originate (compatibility readers and
  editors);
- breaking changes bump the version, ship a one-way migration with a backup
  path, and keep the old reader until the replacement is confirmed;
- unknown enum values are rejected with `SP-FMT-003` unless the format
  explicitly defines an "unknown" fallback;
- migrations are explicit commands/features that can be rolled back from the
  backup; no silent in-place rewrite;
- `config.json` readers accept unversioned legacy files indefinitely until a
  later feature records a deprecation date.

### 7.1 Full training resume and bundle publication

P3-F07 classifies model-only initialization versus resumable training. PLY
alone does not contain optimizer/sampler state. P5-F05 depends on P5-F02 and
P5-F03 and records model, Adam moments/counts, step/schedules, RNG/sampler,
refinement state, dataset/split identity, resolved-plan digest and capability
requirements. Unsupported/missing state cannot silently initialize a fresh
optimizer and report full resume.

Publication uses immutable generations: sync blocks → validated hashed
manifest → completion marker → publish generation → atomically replace current
pointer → platform directory sync. P1-F05 supplies file primitives; it does
not already implement this multi-file protocol. Readers ignore incomplete
generations; prior complete generations and legacy readers are preserved.
All publication boundaries need failure injection, including post-publish
durability failures. Rust extension metadata and reference-compatible export
must be documented separately; old files are not silently rewritten.

P5-F07 compares uninterrupted `N+M` against `N`→save→new process→`M`, checking
parameters, optimizer, sampling and metrics under declared exact/tolerance
semantics. Details and required state are in
[development gates](../development-gates.md).

## 8. Cross-entry consistency

- CLI and UI are adapters over the same `spirula-application` session commands
  and events (P1-F07/P1-F09 early, P6-F01 full integration). Neither implements
  training, IO or GPU logic.
- The CLI maps events to text; the UI maps them to widgets. Both print the
  same `code`, `message` and terminal outcome for the same fixture run.
- The session owns the dataset, engine/GPU context, checkpoint writes and
  cancellation token. There is no process-global engine.
- The same fixture under CLI and UI must produce the same state sequence,
  error code and saved checkpoint (P6-F06 acceptance).

## 9. Reference mapping and intentional divergences

| area | reference | this contract |
|---|---|---|
| errors | `std::runtime_error` with English text | typed code + category + context; text retained in `message` |
| CLI failure | `error: <message>`, exit 1/2/130 | same, plus opt-in `(code: ...)` |
| cancellation | atomics for training/SfM; no token for parse/load/export | one cooperative token with declared checkpoints |
| session | process-global engine, one session | session-owned context, one application session per instance |
| checkpoint write | direct writes, no completion marker | file-level temp + atomic replace (P1-F05); bundle completion marker (P5-F05) |
| checkpoint version | `format_version` written but not validated | validate on load, reject unknown with `SP-FMT-003` |
| config | no schema version | versioned reader with legacy defaults |
| GPU errors | sticky string, step-level check | typed errors + diagnostics events, per-resource labels |
| shaders | Slang to SPIR-V | WGSL with explicit version/layout contract |
| server/UI | in-process engine access | UI only sees application events |

The reference's user-visible log lines, exit codes and file formats remain as
recorded in [subsystem-inventory.md](subsystem-inventory.md) section 14 unless
a row above explicitly changes them.

## 10. Acceptance tests for later features

| contract | owner | test |
|---|---|---|
| error catalog/display/exit codes | P1-F01 | code snapshot, category/retryable, CLI text and exit table |
| cancellation idempotency and terminal outcome | P1-F03 | repeated request, cancel before start, cancel during load/train/save |
| command/event ordering and bounded delivery | P1-F07/P6-F01 | one canonical terminal, source seq gaps, snapshot/replay resync, stopped consumers, bounded logs and responsive cancellation |
| application state machine / training worker | P1-F07/P5-F01 | owner transition table, invalid-command rejection, stale run updates, step boundaries |
| GPU error mapping and labels | P2-F05 | injected submit failure, OOM, device-lost/stall |
| shader and pipeline key | P2-F04 | compile error carries file/line; layout/version changes create a new key |
| version rejection/migration | P1-F02/P3-F07 | legacy config accepted, unknown version rejected, backup preserved |
| full checkpoint resume | P5-F05/P5-F07 | publication fault injection, full state/digest checks, new-process N+M comparison |
| executable configuration | P5-F08 | unsupported/range/capability errors, canonical resolved digest; compatibility reader unchanged |
| CLI/UI parity | P6-F06 | same fixture, same state/error/terminal outcome |

Contract text is checked for internal consistency (every referenced code is in
the catalog, every command has a terminal event, every state has a transition
out) by the Phase 0 document/status checker.

P4-F09 extends the existing narrow GPU compute family with
`dispatch_projection_vjp` (projection-vjp v1 / parameter_vjp / layout1).
The three-buffer ownership, context/generation, range, alias and retained-submit
contracts are unchanged. Render owns shader packing, parameter derivatives and
f32 capability/resource preflight; see [projection VJP](../phase-4/projection-vjp.md).

P4-F10 raster-vjp v1/layout1 explicitly clears then accumulates full-source
f32 gradients using portable u32 CAS. Numerical nondeterminism is measured;
accepted timeout resources remain context-owned until settled. See
[GPU backward](../phase-4/gradient-aggregation.md).
