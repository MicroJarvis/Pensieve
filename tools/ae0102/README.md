# AE-01/02 reference protocol

This bundle freezes the shared Truck recipe and effective configuration used by Rust and the pinned Spirula Studio reference for Issue #84.

The checked-in files contain the 251-image input inventory, 219/32 interval split, camera conversion from COLMAP metadata to the actual 979x546 JPEG size, the 136029-point deterministic initial PLY, the 251-field effective-config ledger, the event dictionary, state summaries, and identity hashes.

The image bytes remain external because the local Truck archive is 179 MB. Every image and COLMAP input has a SHA-256 entry in `fixtures/ae0102/input-inventory.json`. The initial PLY is derived from `sparse/0/points3D.bin` with the conversion recorded in `fixtures/ae0102/initial-ply.json`.

Follow the [CPU-only reproduction commands](../../docs/phase-5/ae-01-02-reference-protocol.md#cpu-only-reproduction-and-self-review) to generate a fresh external bundle from the pinned Git objects, archived releases, C16 launch and export records, and T07 step evidence. The generator treats the historical commands as text and publishes the directory only after validation.

Set `SPIRULA_FIXTURES` to the parent of the generated `ae0102` directory to run `cargo test --offline -p spirula-io --test ae0102_reference` against that bundle. The same tests check the repository fixtures by default.
