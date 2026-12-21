# AE-01/02 reference protocol

This bundle freezes the shared Truck recipe and effective configuration used by Rust and the pinned Spirula Studio reference for Issue #84.

The checked-in files contain the 251-image input inventory, 219/32 interval split, camera conversion from COLMAP metadata to the actual 979x546 JPEG size, the 136029-point deterministic initial PLY, the 251-field effective-config ledger, the event dictionary, state summaries, and identity hashes.

The image bytes remain external because the local Truck archive is 179 MB. Every image and COLMAP input has a SHA-256 entry in `fixtures/ae0102/input-inventory.json`. The initial PLY is derived from `sparse/0/points3D.bin` with the conversion recorded in `fixtures/ae0102/initial-ply.json`.

Follow the [CPU-only reproduction commands](../../docs/phase-5/ae-01-02-reference-protocol.md#cpu-only-reproduction-and-self-review) to generate a fresh external bundle from the pinned Git objects, archived releases, C16 launch and export records, and T07 step evidence. The generator treats the historical commands as text and publishes the directory only after validation.

R5 records a blocked controlled first delivery. The controlled C++ disk loader returned image 150 and Rust returned image 240. The historical T07 event covers Rust alone. R6 retains two quarantined natural-default clock observations, where C++ returned `000046.jpg` and Rust returned `000039.jpg`. R7 uses the production default path with no `--seed` in either command, and both independently resolve seed 42, issue and deliver `000240.jpg`. The decoded RGB8 bytes still differ at byte offset 1, so the CPU gate remains blocked. The [receipt](r5-lock.json) binds the external originals, producer sources and command files. The build script compiles host programs. Only run the offline comparator against the archived originals. The sampler executables document a single capture per path.

R7 records the CPU decoder diagnosis in `state-summary.json:default_path.decoder_diagnosis`. The same 434990-byte JPEG is decoded at 979x546 with RGB interleaving and 2937-byte rows on both sides. C++ uses stb_image v2.30, while Rust uses image 0.25.10 backed by zune-jpeg 0.5.15. Their 4:2:0 chroma upsampling and fixed-point YCbCr-to-RGB arithmetic differ, so the byte-level first difference is preserved and the GPU gate remains blocked.

Set `AE0102_ORIGINALS` to the extracted originals and `SPIRULA_FIXTURES` to the parent of the generated `ae0102` directory. Strict generation and consumption reject the missing paired step. Use `--diagnostic-only` for generation and `AE0102_DIAGNOSTIC_ONLY=1` for the external Rust test to verify the blocked record and replay the original CPU bytes. The local fixture test pins the record and also replays when `AE0102_ORIGINALS` is supplied.
