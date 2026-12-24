# AE-01/02 reference protocol

This bundle freezes the shared Truck recipe and effective configuration used by Rust and the pinned Spirula Studio reference for Issue #84.

The checked-in files contain the 251-image input inventory, 219/32 interval split, camera conversion from COLMAP metadata to the actual 979x546 JPEG size, the 136029-point deterministic initial PLY, the 251-field effective-config ledger, the event dictionary, state summaries, and identity hashes.

The image bytes remain external because the local Truck archive is 179 MB. Every image and COLMAP input has a SHA-256 entry in `fixtures/ae0102/input-inventory.json`. The initial PLY is derived from `sparse/0/points3D.bin` with the conversion recorded in `fixtures/ae0102/initial-ply.json`.

Follow the [CPU-only reproduction commands](../../docs/phase-5/ae-01-02-reference-protocol.md#cpu-only-reproduction-and-self-review) to generate a fresh external bundle from the pinned Git objects, archived releases, C16 launch and export records, and T07 step evidence. The generator treats the historical commands as text and publishes the directory only after validation.

R5 records a blocked controlled first delivery. The controlled C++ disk loader returned image 150 and Rust returned image 240. The historical T07 event covers Rust alone. R6 retains two quarantined natural-default clock observations, where C++ returned `000046.jpg` and Rust returned `000039.jpg`. R7 uses the production default path with no `--seed` in either command, and both independently resolve seed 42, issue and deliver `000240.jpg`. The archived R7 Rust RGB8 output retains its offset-1 mismatch as historical evidence. The repaired Rust production decoder now matches the frozen C++ RGB8 byte-for-byte, so the CPU gate passes while the S0/S1 publication gate remains blocked. The [receipt](r5-lock.json) binds the external originals, producer sources and command files. The build script compiles host programs. Only run the offline comparator against the archived originals. The sampler executables document a single capture per path.

R7 records both the historical decoder mismatch and repaired CPU alignment in `state-summary.json:default_path.decoder_diagnosis`. The same 434990-byte JPEG is decoded at 979x546 with RGB interleaving and a 2937-byte row stride. C++ uses stb_image v2.30, and Rust uses the `stb_image_nrp` scalar production path. The repaired RGB8 output is bytewise equal to C++ with SHA-256 `a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748`, while the archived R7 Rust output and its offset-1 mismatch remain preserved.

The Rust JPEG path is fail-closed. If `stb_image_nrp` rejects a JPEG, the production loader returns a typed decode error and does not switch to the `image` crate, because no independent bytewise equivalence evidence exists for a second decoder. `identity.json:candidate` binds reviewed commit `6dd51fca43306d04c3b57220f983eb639d65bb6e`, tree `b4006c84f290cde2736bce30ec2feaffa949e5a4`, the report hash, and the non-self fixture/recomputation binding hashes.

Set `AE0102_ORIGINALS` to the extracted originals and `SPIRULA_FIXTURES` to the parent of the generated `ae0102` directory. Strict generation and consumption reject the missing paired step. Use `--diagnostic-only` for generation and `AE0102_DIAGNOSTIC_ONLY=1` for the external Rust test to verify the blocked record and replay the original CPU bytes. The local fixture test pins the record and also replays when `AE0102_ORIGINALS` is supplied.

`tools/ae0102/regress-r7.sh` builds its replay binary in the caller-provided build directory through `bash tools/ae0102/replay.sh`, so it has no dependency on a pre-existing `ae0102-replay` executable.

## R7 CPU interface review

The CPU delivery mode is `--check`. C++ uses the independently restored
candidate `1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a`. Both checks consume one
default B1 delivery and exit before device initialization or training. The gate
requires a clean checkout at the exact Rust build commit and tree.

From the task worktree, set `AE0102_CPP` to the clean candidate and `WORK` to a
fresh absolute directory outside both checkouts. Use the formal R7 entry point.

```sh
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
AE0102_ORIGINALS="$(dirname "$r7")" bash tools/ae0102/build-host.sh "$WORK/build"
bash tools/ae0102/probe-interface.sh "$WORK/build" "$r7" "$WORK/interface"
bash tools/ae0102/regress-interface.sh "$WORK/build" "$WORK/interface" "$WORK/negative"
```

The gate compares the entire external manifest to the versioned lock before
checking every file, including the three base evidence records. It requires
`config.data`, `launch.cpp[4]` and `launch.rust[3]` to identify the same dataset,
then resolves the external physical Truck directory against the R7 relative
inventory. The gate rebuilds the inventory in byte order, excluding only the
top-level logs directory. It rejects links, missing or extra inputs and changed
bytes. It compares the delivered JPEG source and the config at `launch.rust[5]`
with the R7 copies. `input-mapping.json` records every relative path, physical
path, digest and both probe inputs. Offline verification regenerates the map
and checks the loader frame paths in both receipts. Legacy arguments must
match those paths exactly. Only the probes create their child directories.
Each result is checked before proceeding. The two index spaces meet at the
COLMAP image ID and filename. Both decoded payloads must match the pinned C++
bytes. Append `--verify` to the interface command to check saved files offline.
The negative suite uses private copies and never repeats a delivery.

## Controlled 300-step window

The #84 window supersedes the standalone first update. Both probes retain the
30,000-iteration Truck schedule, default seed 42 and B1. CPU admission compares
219 names and the next 81 on copied sampler states. Each side checks the actual
order, and Rust also checks all decoded frame hashes against C++. The supervisor
requires successful entry and resource checks and the eight-file Release manifest
before this window. Its one attempt covers both children. Do not launch a
separate first step. The first-update strict comparison still controls the final
seal, together with the 300-step evidence.

Each curve line records the completed step, consumed filename, RGB SHA-256,
current loss, active count, cumulative seconds and macOS peak RSS in bytes.
S0 is the initial state. For updates 1, 10, 50, 100, 200 and 300, renderN holds
the pre-update training loss input in interleaved little-endian float RGB,
rgbN (rgb for step 1) holds its RGB8 target, and SN holds the post-update
source rows. Use matching training views only. Diagnostic times include the
readbacks. They cannot certify held-out quality or production performance.

The first C++ projection and screen_gradient use 10 float lanes per packed
row (xy, conic, opacity, depth, RGB) and indices maps to source rows as i32.
Rust projection contains 17 words per source row before the scan, with
visibility at word 15. The existing staged gradient streams remain separate.

For a fresh review, build in `$WORK/build` as above, then run the following
CPU suite once. It includes both delivery checks and their negative suite.

```sh
bash tools/ae0102/review-cpu.sh "$WORK"
bash tools/ae0102/regress-entry.sh "$WORK"
```

Both native entry points check their own executable path and the embedded
gate digest. The gate replays both CPU receipts, verifies the input inventory,
the clean build and its source identity, then matches every prerequisite
status, log and binary against `$WORK/cpu.sha256`. The seal is created once
in a fresh external directory. Both entry points compare the ordered list
of 39 absolute paths and digests, then pass the digest of those checked
bytes to the validator. Direct `--preflight` stops here. The entry suite
exercises both positive paths from a directory containing unrelated files
of the same names and repeats the device-free check from `/` after review.
Issue #84 removes the review-signature gate. `review.sha256` remains an
optional unsigned audit receipt when generated by the CPU suite. No
`review.sha256.sig`, `allowed_signers`, or independent signature verification
is required for the reproducible candidate. `--review` remains a CPU and
identity pre-dispatch check and exits before device setup. Review the CPU
receipt and entry rejection log as part of the offline evidence review.

The supervisor in `step-validator` owns the entire attempt after the CPU
pre-dispatch checks. It creates `attempt/run.json` once and launches each
child with only HOME, PATH and LC_ALL. Admission checks both parent images
through macOS libproc and consumes a grant over the child's stdin pipe.
The grant binds that PID, the run nonce and both input identities.
The supervisor waits for a normal zero exit, records the child status and
independently replays its seal before publishing `complete-cpp.json` with an
exclusive hard link. Rust must verify that exact record and the C++ artifacts
before claiming its slot. Failures retain the attempt directory and logs.

The final `complete-rust.json` covers both probes, source commits and trees,
consumed RGB, receipts, the C++ completion digest and all twelve staged
artifacts. The runtime pair reader rechecks this chain against the active
build and uses the original tolerances in `paired.rs`. The separate `r7.rs`
archive retains its own historical producer and input locks.

The default single-view Q1 plan requests fused updates with split enabled.
The effective B1 schedule disables split. Without a residency override the
worker takes the staged GPU branch. The committed observation must report
`staged_gpu=true` and `queued_projection=false`. Both Rust plans are saved.
The probe re-admits the CPU recipe against the device report before the
step, and the reader rebuilds the plan and checks its canonical digest.

Every synchronous readback checks the backend's first error before exposing
data. A final check runs before C++ sealing. The host-only contract suite
uses a mock backend and child processes for failure injection, including
partial copies, late errors, signals and the interval after sealing but
before process exit. Its ignored helper runs only as a child of those tests.

The C++ build replaces two host objects in the probe link to read the
current device reductions before asynchronous display and the initialized
FPBO storage before the age increment. Rust retains the committed loader
payload on request and records the effective update and weighted loss terms.
Both readers preserve ages, 16-bit non-SH moments, 8-bit SH moments, 16-bit SH
values and bounds in native order. The validator decodes them again, checks
the single-scale RGB L1 and SSIM decomposition, computes signed S1 minus S0
in source row order and binds the event to the five artifact hashes.

The Rust staged observer streams eight additional files under `attempt/rust`
and binds them in `rust.raw.json`. The paired seal retains the original twelve
artifacts and includes these nine additional digests. See the [binary layouts
and source index](../../docs/phase-5/ae0102-r7-scale-order-followup.md#新批次的-rust-原始输入导出).
The active mask comes from the shader branch itself. Its extra output and
readback consume four bytes per source row each, within the existing budget.
A partial stream, unexpected execution route, wrong batch, or changed index
prevents completion. Historical attempts remain quarantined.

## Independent status and audit receipts

A formal evidence directory can be audited without changing its preserved
artifacts. Run the receipt generator with a separate output directory.

```sh
bash tools/ae0102/record-audit-receipts.sh \
  /absolute/formal-evidence \
  /absolute/offline-receipts
```

The command verifies the current `formal-audit.sha256`, derives standalone
`entry.status` and `resource.status` files from the recorded gate statuses and
resource snapshots, and writes `release-artifact-summary.json` with the exact
current audit SHA and audit-verify SHA. The accompanying
`release-artifact-summary.sha256` and `receipt.sha256` are rechecked before the
command exits. The source evidence directory is read-only to this command.

Keep post-run receipts outside a fresh work directory. CPU review can precede
entry and resource checks. The 300-step gate requires their statuses as regular
files containing one zero and a newline. When present, `review.sha256` must
match this work directory's CPU receipt, entry status and entry results in
that order. The required pre-device `release-artifact-summary.sha256` must
match the ordered absolute paths and digests in `supervisor.rs::RELEASE`
for this CPU receipt, build, sources, Release binaries and statuses. A
historical audit summary cannot satisfy that check. The supervisor freezes
which receipts exist and their hashes before handing off to either child.
Admission rechecks the CPU digest and the run binding, and both events use
the verified run values. Missing, changed or added receipts after that
snapshot block admission or completion.
