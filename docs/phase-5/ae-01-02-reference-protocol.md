# AE-01/02 reference protocol and Truck initialization freeze

Issue #84 freezes the shared recipe and effective configuration before later training comparisons. The bundle is under [`fixtures/ae0102`](../../fixtures/ae0102) and is validated by [`ae0102_reference.rs`](../../crates/spirula-io/tests/ae0102_reference.rs).

The reviewed Rust candidate remains closed to commit `6dd51fca43306d04c3b57220f983eb639d65bb6e` and tree `b4006c84f290cde2736bce30ec2feaffa949e5a4`. The isolated production probe is separately bound to source commit `7f14c174f0a74c7e5d46ba20a67e8f998fc33b9b` and tree `7d2faf9ff20b2f6fa417fe40b9663b756ab84335` in `identity.json:production_probe`. The R7 archived producer and the earlier aligned producer remain separate historical layers.

## R5 decision · first delivery blocked

Issue #84 remains blocked before the first update. The original C++ sampler selects a clock seed. Under the separately authorized seed-42 configuration both schedulers issued image 240 first. The C++ DISK loader returned image 150 first while Rust returned image 240. These are single CPU observations of loader delivery. GPU probes, GPU executions, committed training steps, retries of the fetch and long runs all count zero. Paired S0/S1, step events, per-field updates and loss comparisons remain unavailable. Full schedule parity belongs to #86. [Review decision](https://github.com/MicroJarvis/rust-spirula/issues/84#issuecomment-7898538039) · [Controlled sampling decision](https://github.com/MicroJarvis/rust-spirula/issues/84#issuecomment-7898676793)

The clean registered worktree and live origin started at `31041045aa72faee017da175b13af63c78971e69`, tree `14c6f571d29712110b34faeec4f0a47356e1eccb`, on `sukie91/ae0102-reference`. R5 used its production crates and C++ `9a24f09927944a795e7ba1bd8243a625bf419479`, tree `f051b7b06f0447c26b823a73591024b94fe43a88`. The two C++ checkouts were clean before and after observation. The handoff carries the post-push HEAD and live lookup. The older four identities below belong to the historical configuration freeze.

## R7 default-path gate · CPU aligned, S0/S1 still blocked

The R7 production candidate aligns the fresh-training default sampler seed to 42 at both configured entry points. Both natural launches omit `--seed`, independently resolve seed 42, produce 986 MT19937-64 draws over the 219-image training schedule, and issue and deliver `000240.jpg` first. The controlled R5 seed-42 record remains diagnostic only.

The historical R7 Rust output remains preserved as an independent pre-repair record. It differs from the C++ RGB8 at offset 1 `(x=0,y=0)`, channel 1, with C++ byte 121 and Rust byte 122, across 292361 bytes with maximum absolute difference 4. The repaired Rust production path decodes the same JPEG byte-for-byte as C++, producing RGB8 SHA-256 `a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748`, with zero differing bytes and maximum difference 0. The CPU default gate passes, while the overall publication gate remains blocked because both S0/S1 artifact sets are absent and the GPU count remains zero. The independent sampler outputs, binaries, source trees, launch and plan hashes are bound in [`state-summary.json`](../../fixtures/ae0102/state-summary.json) and [`identity.json`](../../fixtures/ae0102/identity.json). The frozen C++ producer is commit `1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a`, tree `e9c21062730752b832ee7434a0c8a36f4583ecf4`, production binary SHA-256 `f4b8d435a5b3df19858dbdf0b2b7205411c1362e182aceb8d64d5586b0b2cb20`. The reviewed aligned Rust candidate is commit `6dd51fca43306d04c3b57220f983eb639d65bb6e`, tree `b4006c84f290cde2736bce30ec2feaffa949e5a4`, production binary SHA-256 `9691110e725a900af5ee4bb430e3548c90ac75fc68afe6167042d4316353c356`. The earlier aligned producer commit remains preserved in the historical identity layer.

The CPU alignment binds the source JPEG as `r7/000240.jpg`, 434990 bytes, SHA-256 `c8f2026d65d75ecf67418b4454455ebb227155be760c1cad0fb2c8d2aceb2792`, with SOF0 dimensions 979x546 and YCbCr 4:2:0 sampling. Both outputs are contiguous interleaved RGB with a 2937-byte row stride, no resize, and no orientation transform. C++ calls `stbi_load(...,3)` in `src/data/DataManager.cpp:448-513` using stb_image v2.30. Rust routes JPEG bytes through the `stb_image_nrp` scalar port in `crates/spirula-io/src/image_probe.rs:400-447` and `crates/spirula-io/src/stb_image_nrp/jpeg.rs:1-2062`. JPEG inputs rejected by this audited path fail closed with a typed decode error. The prior `image` decoder compatibility fallback is disabled because no independent bytewise equivalence evidence exists for inputs it would accept. Source hashes, fallback policy, and aligned output checks are recorded under `state-summary.json:default_path.decoder_diagnosis`.

R6 remains preserved as quarantined historical evidence. Its C++ clock-seed observation returned `000046.jpg` and its Rust clock-seed observation returned `000039.jpg`. Those records do not define the R7 default gate.

### External originals and applicability

Worktree root `/Users/tfjiang/orca/workspaces/rust-spirula/ae0102-reference`. The preserved archive `artifacts/ae0102-r5/originals.tar` has SHA-256 `e19e7a4e92729bd3f6dcfe79f7f403372d3e3ab1ffe689e2087c4ca3b28efb71`. Its extracted directory is `artifacts/ae0102-r5/originals`. The [out-of-bundle lock](../../tools/ae0102/r5-lock.json) hashes every original, source, build input list and producer. Its SHA-256 is `d0c1062c0388fe09d4ab002d146edaffeae17ad0edbae4df9dc85a0f6078af41`. Both entry points independently pin the final diagnostic index. The lock is outside the supplied fixture root.

| R5 evidence | SHA-256 |
| --- | --- |
| C++ active rows, cpp.bin | `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039` |
| Rust active rows, rust.bin | `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039` |
| cpp.json | `c6b6bbfc35d19eaf31f1950e77fb9aa6c9ccffcb63c15ecec7aad09029c6b700` |
| rust.json | `b4078e13625d2f5c4de826f62d1f853e16b7686f8e3fa9c7bea95cfdabc0658c` |
| cpp-sampler.json | `a7e699dd9e4f72556d77c8f5405e51ea908e09e74f2fedb9bfa29f9ae89a066f` |
| rust-sampler.json | `d008f289ab64d2cf8ce23fa4512b6fe3bfd8cb62d35a9b9df2ae5e78b9a2f428` |
| rust-schedule.txt | `32c3e87fe6ecc4b3a4901176cd9c3a0c95786e5cd5a9096aaf867913a58c9b90` |
| host.json | `fa0f9a67f964f852dce4ff1ad8365a6f8c81239a0909872c619eb2a11e8d56e8` |
| state-summary.json | `91abd2a1a997445a215e506c622f07ca3473bc033740d067ab17629a88c29f15` |
| recomputation-evidence.json | `6f76531582bc38873c6a373bc671d6dbe66d8553bac3ecf344b3bc9eeb18d550` |

The [build script](../../tools/ae0102/build-host.sh) uses the archived portable C++ objects and libraries, Apple clang 21.0.0 with dead stripping, and locked offline Rust 1.100.1 release crates on arm64 macOS. A fresh build reproduced all four binary hashes. The analyzer hash is `fde9c0a7b51f39b193770273931dcc60fc37dc95b90ce9a549886b35c859e0ac`. The initial observations and controlled fetches each exited 0 per side. The archive preserves their exact commands in `commands.txt` and `controlled-commands.txt`, with the build run from the workspace and observer commands from `target/ae0102-r5/originals`. The original `TrainerCore.cpp` and `controlled.diff` document the single configuration override at line 1382. The actual standalone [C++ sampler](../../tools/ae0102/sampler.cpp) constructs `DataManagerConfig` at line 33 and accepts an optional controlled seed at lines 34–40, while the no-argument path leaves the C++ seed at zero. The diff is explanatory. All four executable inputs are archived. The reproduction below reads captured fetches exactly once per comparison and only rebuilds binaries.

The CPU observers use the independent C16 materialized exports below with the verified Truck root, split, 3dgs medium, 30000-step schedule and initialization seed 42. Rust uses the host-test Noop plan for CPU admission and matches the C16 prepared digest. Its plan digest is local to that admission. The Rust startup event and T07 first commit remain historical. All 251 fields compare with 7 raw type and 10 raw value differences, zero unresolved differences and zero missing or unknown fields. The sampler seed sits outside those 251 fields.

### Initialization and projection

Before observation the [field and sample plan](../../tools/ae0102/r5-plan.json) was recorded in the task at 09:25:52 Shanghai, SHA-256 `cb6c5045910750757b406035d81c996291657ccd18fe6ca000bf137845567476`. The [additional first-delivery rule](../../tools/ae0102/r5-controlled.json) followed at 09:31:40 before sampler observation and projection, SHA-256 `96ca7f39ec882c6842ff978cf5b0fb85a3c40f3ec84af204d22a9182c82b042a`. The original limits apply to every sample. Exact checks cover ID, shape, zero higher SH, frame identity and visibility. Each scalar uses absolute plus relative tolerance times the absolute C++ value. Smooth f64 center and raw transform use 1e-8/1e-6, unit rotations 1e-5/1e-3. Coordinates, frame transform, log scale, logit and DC use 2e-6/2e-6 based on 16 f32 eps for arithmetic and conversion. K allows 0.000125 px, projection 0.002 px and depth 0.000005 scene units. The plan records the rounding budget at depth ±2 and the 0.25 px edge margins. [Parity plan](spirula-3dgs-parity-plan.md)

[observe.cpp](../../tools/ae0102/observe.cpp) calls `TrainerSession::load_dataset` and `seed_world(resolve_color(cfg))` following TrainerCore.cpp:964–1049,1269–1270,1534–1536. [observe.rs](../../tools/ae0102/observe.rs) reads tensors after native_production_init.rs:248–305. Both sides have 136029 distinct live rows, capacity 1000000, center mode none, zero center, identity raw-to-file, unit relative factor and train frame scale 5.160647869110107. The training-frame transform and normalized rotation are stored per side. The C++ reader discards point IDs. The observer restores them in points3D.bin order after checking every centered XYZ, RGB and float mean. Rust checks prepared point IDs and means. Ordered u64 ID SHA-256 is `24cfa3b3c8a5425efc0a22b0d0bd215c74f0009689c0a88fcd2ee63a7e6aeb5b`. Each little-endian 244-byte row stores that ID and 59 f32 values in order XYZ, WXYZ, three log scales, opacity logit, three SH DC, 45 higher SH. Both 33191076-byte files agree bytewise. Every field has max absolute error 0. Per-field min, max and independent byte digests are in the state summary.

[compare.rs](../../tools/ae0102/compare.rs) uses actual fitted K and OpenGL row-major c2w for training slots 0 and 218 plus both first-delivery identities. It backprojects once through the C++ pose, then evaluates the same world XYZ via each pose transpose with positive forward depth −Z and image Y down. Each frame covers center, four inside edges, four outside edges and behind. Visibility agrees on 40/40 with five visible per frame. The last two rows compare the corresponding camera on each side independently of fetch order.

| JPEG | max abs u px | max abs v px | max abs depth |
| --- | ---: | ---: | ---: |
| 000002 | 3.694e-5 | 1.907e-5 | 1.061e-7 |
| 000251 | 3.036e-6 | 2.243e-5 | 6.225e-8 |
| 000240 | 1.805e-5 | 1.574e-5 | 9.724e-8 |
| 000150 | 2.620e-5 | 8.866e-6 | 7.238e-8 |

### First divergence and self-review

**Default path.** The Gaussian initializer uses 42 in TrainerCore.cpp:232 and seed_rng.rs:13–14. Training sampling is separate. The R7 C++ TrainerSession production constructor and Rust configured-native entry both materialize absent training seed as 42 before their MT19937-64 group and step shuffles. Both natural launches omit `--seed`, resolve 42, and deliver `000240.jpg` first. The archived Rust decoder output retains the historical offset-1 mismatch, while the repaired Rust production path is bytewise equal to the frozen C++ RGB8. The CPU gate passes and the publication gate remains blocked on missing S0/S1 artifacts. R6 clock-seed attempts remain historical quarantine records.

**Controlled path.** For Truck, B=1, uniform, disk, no progressive resolution. At C++ DataManager.cpp:903,1204–1215,1887–1889,1991 and Rust native_uniform_schedule.rs:23–86,184–200,268–291 both use MT19937-64, group rewind, epoch group shuffle and step shuffle. Rust implements forward swaps with low-bit rejection. The [Rust fetch](../../tools/ae0102/sampler.rs) uses the CLI seed and actual schedule, trace and loader. The two captured 219-name inputs, post-shuffle groups and first epoch issue list agree after mapping C++ subset indices to Rust global indices. All 312 state words agree after aligning libc++ lazy and Rust eager twists at cursor 50 (986 Rust draws), SHA-256 `af3b8a4e3a56af4d2adce4ea9542bc310d3356d0c10401d76e7fcaecc919f529`.

- Both first issues map C++ 209 to Rust 239, image ID 240, `000240.jpg` SHA-256 `c8f2026d65d75ecf67418b4454455ebb227155be760c1cad0fb2c8d2aceb2792`. The archived Rust output SHA-256 is `5fd99112c2f0f69994d5569cd6543dd7ef064f0fe38eafc42d682c3a485b142d`. The repaired production decoder output SHA-256 is `a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748`, equal to the frozen C++ output.
- The first C++ return was the second issued slot 130, Rust global 149, image ID 150, `000150.jpg` SHA-256 `338acb202a72adba1e1f259bb6de70671528d8a1bb882517ab14b44518f5c7c2`. Its RGB8 SHA-256 is `be92f978d6396a4f18ccac8d416f3247f265985a3bdee61e6f9cb46b18e21524`.

DataManager.h:79–85 configures 16 RGB workers and prefetch 4. DataManager.cpp:2264–2265 enqueues issued work, 2374–2379 publishes completed steps, 2463–2478 pops ready work. Rust native_model_owner_step.rs:1499,2225–2242,2783–2816 requires issue order and checks the decoded frame. The R7 default observation covers one natural loader delivery of the same JPEG. Delivery identity and decoded-input identity are proven for the repaired CPU path. No GPU or optimizer step followed, and paired S0/S1 evidence remains unavailable.

## Historical baseline and source identity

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
| Historical frozen Rust Release SHA-256 | `822694664c741f203caef6004755866c32c713f696a0ce0776b4eb7b920fd5b1` |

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

The `default_path` section of the state summary records the R7 natural-default CPU observations. It includes both producer binary hashes, historical and aligned RGB hashes, requested and resolved seed information, source-line references, first delivered frame IDs, the preserved historical RGB8 first difference, the repaired bytewise comparison, and the blocked GPU count. R6 clock-seed attempts and the controlled seed-42 sampler remain diagnostic evidence and are excluded from the default gate.

- Step 0 comes from `31f2a1d8021abd00ec5f20e64a405ccbd0e28674:docs/phase-5/c16-01/run.txt`, SHA-256 `3a7122551dd03dc86c3352db5232d8ad040cbdaf8f6b083fa3a05c8d2e761f56`. Line 81 reports cancellation at zero steps. Line 86 records 136029 initial points, consistent with [FT0](ft0-direct-baseline.md).
- Step 1 comes from `t07-ft8-20261220/run-30000/train.stdout:3`, full file SHA-256 `5892c774778aa0473b6e24d8fbfca0c0faca85258da088c4375dd83efdec746b`. The record is `StepCommitted` with integer step 1 and 136029 splats. The event hash excludes the line terminator. The generator checks the full event against `supervisor.json`, the prepared digest against the C16 startup stream, and the command and configuration against the archived launch. Only the config path and output prefix move. The shared recipe uses 3dgs medium, 30000 steps, seed 42, interval 8 and 4096 MiB. The 255-file Truck inventory digest is `5992f35724777d9bde5bb64bad092a5d8625db7b5036f228b103b254803f63c8`.
- The historical run failed with `SP-GPU-004` after 3500 steps. This evidence supports the first event only. The historical `T07-FT8-30000-report.md:64` prints a 63-digit supervisor digest. The generator pins the measured 64-digit SHA-256 `514d6ccc03489dbab306ff7bb72a1e75453c567281954e4fb0e1ac809005f060` and checks the raw stdout independently against the digest on line 60. Missing or altered evidence blocks publication.

## CPU-only reproduction and self-review

### R10 structured-originals replay

The R10 replay used the complete structured originals root at `/Users/tfjiang/Projects/ae0102-r7/originals`. The root contains `base/`, `r5-lock.json`, `r6a/`, `r6b/`, `r7/`, `r7-originals.sha256`, `run.txt`, and `t07/`. A flat directory entry is not accepted because `tools/ae0102/regress-r7.sh` copies and validates these relative paths before replay. The directly reproducible command from the worktree root is:

```sh
AE0102_ROOT=/Users/tfjiang/Projects/ae0102-r7/originals
AE0102_WORK=$(mktemp -d /tmp/ae0102-r10-regress.XXXXXX)/work
AE0102_BUILD=$(dirname "$AE0102_WORK")/build
bash tools/ae0102/regress-r7.sh "$AE0102_ROOT" "$AE0102_WORK" "$AE0102_BUILD"
```

This command exited 0. It rebuilt the replay binary through `tools/ae0102/replay.sh`, passed the seven local protocol tests, passed every mutation and dual rejection, checked all six missing-original cases, preserved the changed-byte rejection, and passed relocation, isolated failure, and clean retry. The original identities used by this run are listed below.

| Original | SHA-256 |
| --- | --- |
| `r7-originals.sha256` | `a5a3f1ed26fcba36d767794b1e222eb9037d7ac212c0fe1962009c4804b9259c` |
| `r7/r7-plan.json` | `8089f0c6a50cde1bcb2277622744b52d7effbbdd873b797bbca37d04e9b04ad7` |
| `run.txt` | `3a7122551dd03dc86c3352db5232d8ad040cbdaf8f6b083fa3a05c8d2e761f56` |
| `r7/rust.bin` | `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039` |
| `r7/cpp-production` | `f4b8d435a5b3df19858dbdf0b2b7205411c1362e182aceb8d64d5586b0b2cb20` |
| `r7/launch.json` | `c1cf456d9566fb1da9e86ee2742281d5f4b008ff5c0d24b08cf40504912bdc22` |
| `r7/config.json` | `996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a` |
| `r7/rust-config.json` | `d2b2adeca266ed7e56e8f78674e1ddaffcd28fa42ea2e57ee128643a34f28eba` |
| `r7/000240.jpg` | `c8f2026d65d75ecf67418b4454455ebb227155be760c1cad0fb2c8d2aceb2792` |
| `r7/cpp.rgb` | `a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748` |
| `r7/rust.rgb` | `5fd99112c2f0f69994d5569cd6543dd7ef064f0fe38eafc42d682c3a485b142d` |

The frozen R7 launch commands identify the C++ producer as commit `1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a`, tree `e9c21062730752b832ee7434a0c8a36f4583ecf4`, and the reviewed Rust candidate as commit `6dd51fca43306d04c3b57220f983eb639d65bb6e`, tree `b4006c84f290cde2736bce30ec2feaffa949e5a4`.

R11 adds isolated production probes at [`capture.cpp`](../../tools/ae0102/capture.cpp) and [`capture.rs`](../../tools/ae0102/capture.rs). The C++ probe links archived objects from the external C16 artifact root after checking the frozen reference checkout at `9a24f09927944a795e7ba1bd8243a625bf419479`, and calls `TrainerSession::load_dataset`, `setup_engine` and `train_step(0)`. The Rust probe constructs `NativeModelOwnerStep` through the production initialization and owner path, and calls `execute_gpu` only in capture mode. Probe source, build inputs, output binaries, interface outputs, recipe, dataset and historical run identity are bound in `identity.json:production_probe`. The C++ and Rust build outputs remain outside this worktree and the frozen C++ tree was clean before and after the build.

The CPU/interface gate passed with zero device opens or executions. Its reproducible command is:

```sh
bash tools/ae0102/probe-interface.sh /tmp/ae0102-probe-build-r11-1797846072 \
  /Users/tfjiang/Projects/ae0102-r7/originals/r7/config.json \
  /Users/tfjiang/Projects/rust-spirula/.worktrees/c16-01-candidate/artifacts/c16-01/identity/report.txt \
  /Users/tfjiang/Projects/rust-spirula/.worktrees/c16-01-candidate/artifacts/c16-01/truck \
  /tmp/ae0102-probe-interface-r11-1797846106
```

The gate observed 136029 points on both sides, resolved seed 42 on Rust, prepared digest `4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`, plan digest `e2fe15c9f48aece1b8e5c4f72f814f7ae98c4c0094f5799f81e1e4c644701981`, and the real production entries named above. One C++ capture was then attempted under the original medium/30000 recipe. It reached Vulkan setup and stopped before `train_step(0)` with `Vulkan backend: dispatch of bilagrid_tv.bilagrid_encode_q16 failed: vkCreateComputePipelines failed (VkResult -1000012000)`. The external runtime also logged a MoltenVK SPIR-V to MSL conversion failure for the bilagrid encode shader.

This is a pre-step infrastructure blocker. The attempt produced only `cpp-interface.json` at `/tmp/ae0102-capture-cpp-final`, SHA-256 `1d15ec15750db32657ef3b5e6e1232db37fe40213fb5d0e9fdbbc5a293406aa7`, and no `S0`, `S1`, `delta`, optimizer, loss or event artifact. Rust capture was not started after the C++ setup failure. GPU execution count is zero, with one C++ initialization attempt and zero committed steps. The 12-item paired artifact list remains blocked and unchanged, and no retry, frame reselection, forced state, fabricated artifact or long training run occurred.

### R12 static-link diagnosis and bounded first-step result

The R11 failure is identified as a probe build-identity mismatch. `VK_ERROR_INVALID_SHADER_NV` is `-1000012000` in `/usr/local/include/vulkan/vulkan_core.h:171`. The R11 probe recorded `@rpath/libvulkan.1.dylib` from `/usr/local/lib`, while the frozen `cpp-host` has no dynamic Vulkan dependency. The archived R7 build receipt requires MoltenVK 1.4.2 linked statically, with archive SHA-256 `4dc79d300904e9584f06cf2ad1b927d53add9486183e306ab020c9eae0824f87`. The isolated probe build now uses that archive and the same Metal, Foundation, QuartzCore, IOSurface, IOKit, CoreGraphics and AppKit framework set, with no loader or ICD path. This repair stays outside the frozen C++ checkout.

The repaired probe source is recorded by the implementation commit and tree in `identity.json:production_probe.source`. Its fresh build root is `/tmp/ae0102-probe-build-r12-static-1797847071`. `capture-cpp` is SHA-256 `704d679ec941292523233fa798b283af45d71b093c0352a75c4b254caa1a0a8e`, and `capture-rust` is `ee4f5bdbeec877d04f249684def5928830103a960e4e90d2b8630fffe30b085e`. The CPU/interface command was run against the unchanged R7 config and Truck input and passed with 136029 points on both sides, seed 42, prepared digest `4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`, plan digest `e2fe15c9f48aece1b8e5c4f72f814f7ae98c4c0094f5799f81e1e4c644701981`, and zero device executions.

After the CPU/interface gate and offline replay regressions passed, the probe ran exactly one serialized first-step capture per endpoint under the original medium/30000/eval-8 recipe. C++ output is in `/tmp/ae0102-capture-cpp-r12-static-1797847605` and Rust output is in `/tmp/ae0102-capture-rust-r12-static-1797847621`. The complete twelve artifacts exist. The C++ hashes are `cpp.S0` `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`, `cpp.S1` `e022213303877e7dd39b0cb9a2c7bf2f77c51e83424849583864cf50471f7802`, `cpp.delta` `1f83a2b9370aa61209c6f825f8a65dcb582a663c19e2e1daff38436fbf121937`, `cpp.optimizer` `52bdf3aa4244057b373b52132554d7126145389763d26a2c8304aa57d2119cea`, and both `cpp.loss` and `cpp.event` `a2855c81ed05a8e59d09dfeab88fa9298c75212efd5088dec36980883d0f9bed`. The Rust hashes are `rust.S0` `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`, `rust.S1` `ae8a10a27c3c75bcef726c4daf74a5fe83626f5f2ac3d17c254be2eb83a01614`, `rust.delta` `c360c6170ee7439650a2088f8b8032a80f176f21a35bd2ebc3eafb4afbcbb53f`, `rust.optimizer` `ea9f96d31a95169f6f7d871a815a9eb5417919aea5574afebda90dd5543a5157`, `rust.loss` `4c9f8d0de7dfeabdad354e75fd9951c9bd57412b82d33ca6a098c1a65802c98b`, and `rust.event` `b07d612c5c34993a4cf6072e3d61431bc7d2a3188da52c45e9ae64da3b3f9507`.

Both S0 files are byte-identical and both events bind `000240.jpg`, frame ID 240, and one committed step. The first post-step difference is in row 0, means[0], where C++ is `-0.12410824745893478` and Rust is `-0.12445209175348282`. Subsequent means diverge substantially, with the largest observed absolute differences exceeding `56866`, so this is a real post-step state split rather than an artifact ordering difference. The paired publication gate remains blocked with the first difference preserved. GPU execution count is 2, committed steps are 2 total across the endpoints, no retry or additional capture was made, and all R11 failure evidence remains retained above.

Run from the worktree root with the archived inputs at their original locations, complete Git history including the C16 branch, the frozen Release and the pinned C++ checkout. Historical commands are data. Use a fresh output root and the original R5 tar. Diagnostic mode admits exactly the frozen blocked record. Strict publication and strict external consumption both reject it because same-frame S0/S1 are missing.

```sh
export AE0102_C16="$HOME/Projects/rust-spirula/.worktrees/c16-01-candidate/artifacts/c16-01"
export AE0102_REFERENCE="$HOME/Projects/spirula-reference-t01-9a24f099"
export AE0102_STEP_RUN="$HOME/Projects/t07-ft8-20261220/run-30000"
AE0102_OUTPUT=$(mktemp -d "$PWD/target/ae0102-replay.XXXXXXXX")
export CARGO_TARGET_DIR="$AE0102_OUTPUT/build"
tar -xf artifacts/ae0102-r5/originals.tar -C "$AE0102_OUTPUT"
export AE0102_ORIGINALS="$AE0102_OUTPUT/originals"
bash tools/ae0102/build-host.sh "$AE0102_OUTPUT/probes"
"$AE0102_OUTPUT/probes/compare" "$AE0102_ORIGINALS" > "$AE0102_OUTPUT/host.json"
cmp "$AE0102_OUTPUT/host.json" "$AE0102_ORIGINALS/host.json"
AE0102_LAUNCH="$AE0102_C16/identity/launch.json"
jq '.rust as $r | ($r | index("--seed")) as $i | .rust = ($r[:$i] + $r[$i+2:])' "$AE0102_LAUNCH" > "$AE0102_OUTPUT/default-launch.json"
mkdir "$AE0102_OUTPUT/default-cpp" "$AE0102_OUTPUT/default-rust"
(cd "$AE0102_OUTPUT/default-cpp" && "$AE0102_OUTPUT/probes/sampler-cpp" "$AE0102_C16/identity/cpp/config.json" "$AE0102_C16/truck")
(cd "$AE0102_OUTPUT/default-rust" && "$AE0102_OUTPUT/probes/sampler-rust" "$AE0102_C16/identity/report.txt" "$AE0102_C16/truck" "$AE0102_OUTPUT/default-launch.json")
python3 -B tools/ae0102/generate.py --diagnostic-only \
  --workspace . --reference "$AE0102_REFERENCE" --dataset "$AE0102_C16/truck" \
  --cpp-binary "$AE0102_C16/release/spirula" --rust-binary target/release/spirula \
  --cpp-export "$AE0102_C16/identity/cpp/config.json" \
  --rust-export "$AE0102_C16/identity/report.txt" \
  --cpp-export-command "$(jq -r '.cpp | join(" ")' "$AE0102_LAUNCH")" \
  --rust-export-command "$(jq -r '.rust | join(" ")' "$AE0102_LAUNCH")" \
  --default-cpp-sampler "$AE0102_OUTPUT/default-cpp/cpp-sampler.json" \
  --default-cpp-rgb "$AE0102_OUTPUT/default-cpp/cpp.rgb" \
  --default-cpp-binary "$AE0102_OUTPUT/probes/sampler-cpp" \
  --default-rust-sampler "$AE0102_OUTPUT/default-rust/rust-sampler.json" \
  --default-rust-rgb "$AE0102_OUTPUT/default-rust/rust.rgb" \
  --default-rust-binary "$AE0102_OUTPUT/probes/sampler-rust" \
  --step-run "$AE0102_STEP_RUN" --out "$AE0102_OUTPUT/ae0102"
diff -qr fixtures/ae0102 "$AE0102_OUTPUT/ae0102"
AE0102_DIAGNOSTIC_ONLY=1 SPIRULA_FIXTURES="$AE0102_OUTPUT" cargo test --offline --locked --release -p spirula-io --test ae0102_reference
cargo test --offline --locked --release -p spirula-io --test ae0102_reference
cargo test --offline --locked --release -p spirula-io --test production_rng --test native_uniform_schedule
cargo test --offline --locked --release -p spirula-train --test ft2_native_initialization
python3 -B -m unittest -v tools/ae0102/test_generate.py
cargo run --offline --locked --release -p spirula-xtask -- fixtures
cargo run --offline --locked --release -p spirula-xtask -- docs
cargo run --offline --locked --release -p spirula-xtask -- policy
cargo fmt --all -- --check
cargo clippy --offline --locked --release -p spirula-io --test ae0102_reference -- -D warnings
git diff --check
```

R5 reproduced 15/15 files bytewise. Local and external diagnostic tests each passed 5/5. Python passed 7/7 with the archives. Uniform scheduling passed 7/7, production RNG 9/9 and native initialization 1/1. Fixtures checked 332 files and 13 formats. Policy, docs, format, focused clippy and whitespace checks passed. The full workspace gate includes GPU tests and falls outside the authorized scope. Local logs are in `artifacts/ae0102-r5/`.

At the clean baseline, three isolated copies missing `initial_model`, `camera_projection` or `step_1.event_sha256` all passed the original 4/4 after index regeneration. The new regression rebuilds all 14 artifact hashes for each mutation and exercises the final staging gate and the actual external test binary in diagnostic mode. Both reject the three omissions, forged event, historical frame, missing side, wrong commit, changed field digest, projection, visibility, delivery, false status, empty missing list, empty checks and historical generation. One changed f32 byte at fixed row count also fails both original-file checks. Missing evidence leaves new destinations absent and previous successful outputs intact. A clean retry reproduces the full bundle. Portable local tests pin the diagnostic index. External consumption additionally requires raw originals and recomputes the full host receipt.

### Historical R3 replay

R3 reproduced 15 files with Rust 4/4 and Python 6/6. The table below preserves the older hashes and scope.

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
| State | `91abd2a1a997445a215e506c622f07ca3473bc033740d067ab17629a88c29f15` |
