# AE-01/02 reference protocol and Truck initialization freeze

Issue #84 freezes the shared recipe and effective configuration before later training comparisons. The bundle is under [`fixtures/ae0102`](../../fixtures/ae0102) and is validated by [`ae0102_reference.rs`](../../crates/spirula-io/tests/ae0102_reference.rs).

## Baseline and source identity

| Item | Identity |
| --- | --- |
| Reviewed HEAD | `f00fc060dda15d4f35be4f7f36105059e2a02aac` |
| Reviewed HEAD tree | `e0b9e98bbb7689cb94ea65c87e779b1a3dacfd66` |
| Semantic repair commit | `a616758ed2b6cbee68f1a9f6edce7b92efb82203` |
| Semantic repair tree | `58cb8331649ff027cb769f435e64984ac141e5bb` |
| Publication docs commit | `f00fc060dda15d4f35be4f7f36105059e2a02aac` |
| Binary build commit | `583aa14d87ce2064ef46221c13f8c8f3921fce02` |
| Binary build source tree | `91d8289e73c61c76108c590ca36ce32f05b11992` |
| Worktree branch | `sukie91/ae0102-reference` |
| C++ reference commit | `9a24f09927944a795e7ba1bd8243a625bf419479` |
| C++ reference tree | `f051b7b06f0447c26b823a73591024b94fe43a88` |
| C++ binary SHA-256 | `80b95e3c70d7482bb1fd9e373cccad6a96c28e22eed813c2c57412e990d469bc` |
| Frozen workspace Rust Release SHA-256 | `05172c4e4bf5024931cb834174f1a4e5d1d87bc4724c9f78a61f83815be83c09` |

The complete identity record is [`identity.json`](../../fixtures/ae0102/identity.json). The seed identity is the SHA-256 of canonical `{"seed":42}` and is recorded with the C++ seed source.

## Repair baseline and independent runtime exports

The semantic repair started at `5047be9acdf5df5e8fa70e8239911b446208daa2`. For review R3 the clean local and live origin branch both resolved to `da11654f4542d3b675f5f1f39817109366873ec1`, tree `37c27c909fb383ca7204fed24e690faabb8b7ecb`. The reviewed publication above is a fixed historical snapshot. The handoff records the subsequent push and live remote lookup.

The generator checks the four commit/tree pairs against Git objects, the two parent relationships and the original build record at `143448a1ebf9986e5bac535aeb8ea762a2dc8642:fixtures/ae0102/identity.json`. This record ties the frozen Release bytes to the original Rust source tree and pins the C++ checkout. The rebuild checks those binaries by length and SHA-256 and reads the archived outputs offline.

The following provenance distinguishes the programs used in the archived capture.

- C++ wrote `identity/cpp/config.json` with SHA-256 `996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a`.
- The C16 Rust CLI wrote `identity/rust.stdout` and cancelled after zero steps. Its archived `bin/rust/spirula` hashes to `8fa1b2fcc67ac2fd09e69d61ed61e33312ef1be5b0d9533a92633da15d94b3cf`. The historical launch pathname now points to a later build. The preserved copy matches the build receipt and the T07 supervisor.
- The C16 report exporter `artifacts/c16-01/probe` hashes to `80242c85d634a9d1dd85795026b76c6f3670d2cb6d6eae24d10ef26504a62266`. It uses the CLI arguments after argv[0] and serializes the configured runtime report. See `afafddbdfd80355c2522a1e85af0cd4563fcdb42:tools/c16-01/probe.rs:50-66` and `tools/c16-01/startup.sh:19-31` at that commit. The archive's `logs/probe-build.log` records the Release libraries. The paired startup streams match byte for byte, as do `identity/probe.out` and `identity/report.txt`, SHA-256 `25531bdb8fe666f9d42890fd2b18f504a92771004d1f051b4f8a15360f0cdedb`. The first JSON line supplies the Rust values. Its remaining frame rows match the C16 frame table.

The historical run baseline is `31f2a1d8021abd00ec5f20e64a405ccbd0e28674`. Its `docs/phase-5/c16-01/build.txt:36-40,55-58` records Rust build source `4ac93a3f289d3230dcde94f99ae922abbbc37a0d`. The two commits have identical crates, Cargo manifests and lockfile. The frozen Rust tree also matches the historical config declarations, serializer and configured input canonicalizer. The [identity manifest](../../fixtures/ae0102/identity.json) records the distinct Git trees, receipts and observed hashes.

The canonical side outputs are [`effective-config-cpp.json`](../../fixtures/ae0102/effective-config-cpp.json) and [`effective-config-rust.json`](../../fixtures/ae0102/effective-config-rust.json). [`effective-config-comparison.json`](../../fixtures/ae0102/effective-config-comparison.json) contains one typed record for each of the 251 protocol fields. The resolved comparison found 0 missing fields, 0 type mismatches, 0 default-value mismatches, 251 provenance differences between the two runtime source paths, 0 numeric differences, 0 value differences, and 0 semantic differences. The independent raw exports contain 7 type and 10 value encoding differences, all recorded with side-specific resolution evidence. Raw export envelope keys `preset` and `schema_version` are recorded as ignored extras, while protocol unknown fields remain empty.

Each ledger field now carries its C++ and Rust runtime consumer, source file and line evidence, output hash, and reference HEAD. The report records each raw runtime encoding difference and its side-specific fallback or canonicalization rule in the protocol artifact. The comparison resolves each side independently from its own runtime export.

## Frozen values

| Value | Frozen result | Evidence |
| --- | --- | --- |
| Truck images | 251 JPEG files | [`input-inventory.json`](../../fixtures/ae0102/input-inventory.json) |
| Actual loaded image size | 979 × 546 | input inventory and camera manifest |
| COLMAP camera metadata | PINHOLE, 1957 × 1091, camera id 1 | [`camera-manifest.json`](../../fixtures/ae0102/camera-manifest.json) |
| Camera conversion | `sx = 979 / 1957`, `sy = 546 / 1091`, applied independently to `fx/cx` and `fy/cy` | `src/data/parsers/DatasetCommon.cpp:629-679` |
| Split | 219 train and 32 eval, zero-based `index % 8 == 0` in eval | `src/data/parsers/DatasetCommon.cpp:196-241` and [`split-manifest.json`](../../fixtures/ae0102/split-manifest.json) |
| Initial point count | 136029 | [`initial-ply.json`](../../fixtures/ae0102/initial-ply.json) |
| Initialization seed | 42 | `src/app/TrainerCore.cpp:232` |
| Background | `background_mode=color`, RGB `[0, 0, 0]` | `src/config/TrainConfig.h:202-204` and `src/app/TrainerCore.cpp:928-930` |
| SH degree and DC coefficient | SH3 and `0.28209479177387814` | `src/config/TrainConfig.h:199` and `src/app/TrainerCore.cpp:314` |
| Scale initialization | configured `0.35`, resolved `0.35` | `src/config/TrainConfig.h:208`, `src/app/TrainerCore.cpp:236` |
| Opacity initialization | configured `null`, resolved `0.1` | `src/config/TrainConfig.h:209`, `src/app/TrainerCore.cpp:237` |

The generated initial PLY is binary little-endian XYZ/RGB. Its SHA-256 is `7e325453123debba62a2c07e6c20c8aab1e38e42828978c6c3a26bdaad05e583`. The source `points3D.bin` identity is recorded alongside it. This is a deterministic input-derived PLY representation. It does not claim to be a trained checkpoint.

## Effective configuration coverage

[`effective-config.json`](../../fixtures/ae0102/effective-config.json) contains the 251-field frozen recipe. The side-specific runtime outputs and [`effective-config-ledger.json`](../../fixtures/ae0102/effective-config-ledger.json) bind every field to its C++ declaration line, C++ read sites, Rust consumer, runtime export provenance, output hashes, and reference HEAD. The ledger records 251 of 251 fields, 100 percent coverage, and zero unknown or missing fields.

The runtime comparison keeps raw values, resolved values, and provenance separate. The protocol resolves the Truck dataset path from the Rust `--dataset` input, applies false for an unset mask-loss flag, treats `off` and null ROI selectors as inactive, restores the requested spherical warp and EXIF orientation consumed by Rust input canonicalization, and resolves color inheritance to Rec.709 and false. `scale_init` has a declared default of `0.35` and a consumer fallback of `0.5`, but this recipe carries the explicit `0.35`. `opacity_init` is declared as null and its consumer fallback resolves it to `0.1`. The 10 raw runtime value discrepancies and 7 raw type discrepancies are preserved in `raw_runtime_differences` and each typed comparison record with exact evidence locations.

## Event dictionary and state summaries

[The event dictionary](../../fixtures/ae0102/event-dictionary.json) defines nine normalized variants. [The state summary](../../fixtures/ae0102/state-summary.json) binds the initial model, camera projection and two independent observations.

- Step 0 comes from `31f2a1d8021abd00ec5f20e64a405ccbd0e28674:docs/phase-5/c16-01/run.txt`, SHA-256 `3a7122551dd03dc86c3352db5232d8ad040cbdaf8f6b083fa3a05c8d2e761f56`. Line 81 reports cancellation at zero steps. Line 86 records 136029 initial points, consistent with [FT0](ft0-direct-baseline.md).
- Step 1 comes from `t07-ft8-20261220/run-30000/train.stdout:3`, full file SHA-256 `5892c774778aa0473b6e24d8fbfca0c0faca85258da088c4375dd83efdec746b`. The record is `StepCommitted` with integer step 1 and 136029 splats. The event hash excludes the line terminator. The generator checks the full event against `supervisor.json`, the prepared digest against the C16 startup stream, and the command and configuration against the archived launch. Only the config path and output prefix move. The shared recipe uses 3dgs medium, 30000 steps, seed 42, interval 8 and 4096 MiB. The 255-file Truck inventory digest is `5992f35724777d9bde5bb64bad092a5d8625db7b5036f228b103b254803f63c8`.
- The historical run failed with `SP-GPU-004` after 3500 steps. This evidence supports the first event only. The historical `T07-FT8-30000-report.md:64` prints a 63-digit supervisor digest. The generator pins the measured 64-digit SHA-256 `514d6ccc03489dbab306ff7bb72a1e75453c567281954e4fb0e1ac809005f060` and checks the raw stdout independently against the digest on line 60. Missing or altered evidence blocks publication.

## CPU-only reproduction and self-review

Run from the worktree root with the archived inputs at their original locations, complete Git history including the C16 branch, the frozen Release and the pinned C++ checkout. The two command strings are data. Only Git, file reads, fixture generation and CPU checks run. The output directory must be fresh or empty.

```sh
export AE0102_C16="$HOME/Projects/rust-spirula/.worktrees/c16-01-candidate/artifacts/c16-01"
export AE0102_REFERENCE="$HOME/Projects/spirula-reference-t01-9a24f099"
export AE0102_STEP_RUN="$HOME/Projects/t07-ft8-20261220/run-30000"
AE0102_OUTPUT=$(mktemp -d /tmp/ae0102-r3.XXXXXXXX)
AE0102_LAUNCH="$AE0102_C16/identity/launch.json"
python3 -B tools/ae0102/generate.py \
  --workspace . --reference "$AE0102_REFERENCE" --dataset "$AE0102_C16/truck" \
  --cpp-binary "$AE0102_C16/release/spirula" --rust-binary target/release/spirula \
  --cpp-export "$AE0102_C16/identity/cpp/config.json" \
  --rust-export "$AE0102_C16/identity/report.txt" \
  --cpp-export-command "$(jq -r '.cpp | join(" ")' "$AE0102_LAUNCH")" \
  --rust-export-command "$(jq -r '.rust | join(" ")' "$AE0102_LAUNCH")" \
  --step-run "$AE0102_STEP_RUN" --out "$AE0102_OUTPUT/ae0102"
diff -qr fixtures/ae0102 "$AE0102_OUTPUT/ae0102"
SPIRULA_FIXTURES="$AE0102_OUTPUT" cargo test --offline -p spirula-io --test ae0102_reference
cargo test --offline -p spirula-io --test ae0102_reference
python3 -B -m unittest -v tools/ae0102/test_generate.py
cargo run --offline -p spirula-xtask -- fixtures
cargo run --offline -p spirula-xtask -- docs
cargo fmt --all -- --check
cargo clippy --offline -p spirula-io --test ae0102_reference -- -D warnings
git diff --check
```

The R3 replay reproduced all 15 files byte for byte. Rust passed 4/4 on each bundle and the Python suite passed 6/6 with the archive variables above. Fixtures verified 332 files and 13 format checks. Docs, format, focused clippy and whitespace checks passed. The full workspace gate includes GPU tests and falls outside this CPU-only review.

| R3 check | Result |
| --- | --- |
| Git and build evidence | A wrong tree, a wrong reference HEAD and same-length replacement binaries on both sides fail. |
| Inputs | Both command roots must resolve to the inventory root. Missing, repeated and conflicting options fail. The complete argument vectors and Rust input config are pinned. Only existing diagnostic logs under Truck's `logs/` are excluded from the input file set. |
| Preprocessing and related fallbacks | `configured_native_train.rs:587-614` consumes the requested values. Rust must emit boolean false and string `none` before restoration. The string `invalid`, numeric zero, true, EXIF `apply` and `orient` fail. Output labels are checked before exclusion. Changed mask loss fails comparison. Pinned raw bytes catch even a fallback-equivalent mutation. |
| Retry isolation | All checks complete in a sibling staging directory. A directory rename publishes one complete generation. Failed retries leave all previous file hashes intact. A new destination stays absent when the step log is missing. |
| Cross-file integrity | [Recomputation evidence](../../fixtures/ae0102/recomputation-evidence.json) binds the other 14 files. Adding one space to the external comparison caused the Rust identity check to fail with exit 101 and `stale evidence for effective-config-comparison.json`. |

| Artifact | SHA-256 |
| --- | --- |
| Comparison | `3b9410cc7a230c654970e2b64d7e6f97703c93925aaff8dee69cd52a4c2a7ec6` |
| Identity | `09520613a50551071266b1b4dbe6d513636edfc76e41c5c30175c62fd6633a14` |
| State | `296c75fb19aeef19990cd1a689d68d1255aceb3b4a1d637ce245824c79eda79a` |
| Recomputation | `276351e603e5dea6707724ad4899613d64adb0cdb256de1c60b8e3ffdac08c13` |
