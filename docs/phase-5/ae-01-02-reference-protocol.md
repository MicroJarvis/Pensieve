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
| Rust binary SHA-256 | `05172c4e4bf5024931cb834174f1a4e5d1d87bc4724c9f78a61f83815be83c09` |

The complete identity record is [`identity.json`](../../fixtures/ae0102/identity.json). The seed identity is the SHA-256 of canonical `{"seed":42}` and is recorded with the C++ seed source.

## Repair baseline and independent runtime exports

The repair started from Rust commit `5047be9acdf5df5e8fa70e8239911b446208daa2` with a clean worktree. The binary used for the captured Rust export was built from `583aa14d87ce2064ef46221c13f8c8f3921fce02`, the source commit recorded in the initial AE-01/02 identity layer. The semantic repair is `a616758ed2b6cbee68f1a9f6edce7b92efb82203`, and the reviewed publication HEAD is `f00fc060dda15d4f35be4f7f36105059e2a02aac`.

`tools/ae0102/generate.py` now requires separate runtime export inputs for both sides. It checks the pinned checkout with `git -C <reference> rev-parse HEAD` and exits before writing generated artifacts when the result differs from `9a24f09927944a795e7ba1bd8243a625bf419479`.

The C++ capture came from `identity/cpp/config.json`, emitted by the pinned C++ training binary. Its raw output SHA-256 is `996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a`, and the binary SHA-256 is `80b95e3c70d7482bb1fd9e373cccad6a96c28e22eed813c2c57412e990d469bc`. The Rust capture came from the runtime report JSON line in `identity/report.txt`, emitted by the Rust configured train entry point. Its raw output SHA-256 is `25531bdb8fe666f9d42890fd2b18f504a92771004d1f051b4f8a15360f0cdedb`, and the binary SHA-256 is `05172c4e4bf5024931cb834174f1a4e5d1d87bc4724c9f78a61f83815be83c09`.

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

[`event-dictionary.json`](../../fixtures/ae0102/event-dictionary.json) defines the nine normalized event variants and maps C++ `TrainingStarted`, `Progress`, `EvaluationFinished`, `ExportFinished`, and `Canceled` to the shared names. [`state-summary.json`](../../fixtures/ae0102/state-summary.json) binds the initial model count, camera projection summary, and existing step 0/1 count observations without starting a new training or GPU task.

[`recomputation-evidence.json`](../../fixtures/ae0102/recomputation-evidence.json) records the offline hash, count, split, dimension, coverage, seed, and resolved comparison checks. Its result states that raw encodings were recorded and the resolved comparison passed. The focused Rust test independently recomputes the fixture hashes and asserts zero resolved type, value, and semantic mismatches.

## Commands and outputs

The following commands were run in this worktree.

```text
python3 tools/ae0102/generate.py --dataset <Truck dataset> --reference <pinned Spirula Studio checkout> --workspace . --out fixtures/ae0102 --cpp-binary <pinned C++ binary> --rust-binary target/release/spirula --cpp-export <C++ runtime effective-config.json> --rust-export <Rust runtime effective-config.json> --cpp-export-command '<recorded C++ export command>' --rust-export-command '<recorded Rust export command>'
exit 0

cargo build --locked --release -p spirula-cli --bin spirula
exit 0

cargo test -p spirula-io --test ae0102_reference
3 passed, 0 failed

python3 -m unittest tools/ae0102/test_generate.py
3 passed, 0 failed

python3 tools/ae0102/generate.py --dataset /tmp --reference . --workspace . --out /tmp/ae0102-head-mismatch --cpp-export /tmp/missing-cpp --rust-export /tmp/missing-rust --cpp-export-command 'cpp export' --rust-export-command 'rust export'
exit 1
reference HEAD mismatch: expected 9a24f09927944a795e7ba1bd8243a625bf419479, got 9a2af531fa0fbe241910d50c3242e9e577bd422b

cargo run -p spirula-xtask -- fixtures
fixtures: ok (332 files verified; 13 format checks)

cargo run -p spirula-xtask -- verify
reference baseline: skipped (no default checkout; parity unverified)
verify: ok (8 checks passed in 190.0s)
```

The full workspace verification command is run before the publication commit. No long training or GPU task is part of AE-01/02. The reviewed and publication identities are recorded below, while the new correction commit and its local/remote comparison are supplied with task completion after the normal push.

## Worktree state at report capture

The worktree started clean at the baseline above. The reviewed AE-01/02 changes are limited to the generator, fixture bundle, fixture manifest entry set, focused test, and synchronized project, phase, capability, and root documentation links. No existing source implementation or unrelated phase artifact was changed. The correction commit, push result, and local/remote SHA comparison are supplied with task completion after publication.

The reviewed HEAD is `f00fc060dda15d4f35be4f7f36105059e2a02aac`. The semantic repair commit is `a616758ed2b6cbee68f1a9f6edce7b92efb82203`, the publication docs commit is the reviewed HEAD, and the Rust binary build commit is `583aa14d87ce2064ef46221c13f8c8f3921fce02`. The reviewed publication capture had matching local and origin SHAs at `f00fc060dda15d4f35be4f7f36105059e2a02aac`. The correction push and its matching local and origin SHA are recorded with this task completion.
