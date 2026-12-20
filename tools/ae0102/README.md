# AE-01/02 reference protocol

This bundle freezes the shared Truck recipe and effective configuration used by Rust and the pinned Spirula Studio reference for Issue #84.

The checked-in files contain the 251-image input inventory, 219/32 interval split, camera conversion from COLMAP metadata to the actual 979x546 JPEG size, the 136029-point deterministic initial PLY, the 251-field effective-config ledger, the event dictionary, state summaries, and identity hashes.

The image bytes remain external because the local Truck archive is 179 MB. Every image and COLMAP input has a SHA-256 entry in `fixtures/ae0102/input-inventory.json`. The initial PLY is derived from `sparse/0/points3D.bin` with the conversion recorded in `fixtures/ae0102/initial-ply.json`.

Regenerate the bundle from a verified local Truck archive with the following command.

```sh
python3 tools/ae0102/generate.py \
  --dataset /path/to/tandt-truck \
  --reference /path/to/spirula-studio \
  --workspace . \
  --out fixtures/ae0102 \
  --cpp-binary /path/to/cpp/spirula \
  --rust-binary target/release/spirula
```

`cargo test -p spirula-io --test ae0102_reference` checks field coverage, zero unknown fields, input and split cardinalities, camera conversion, initial PLY count and hash, event names, and identity hashes.
