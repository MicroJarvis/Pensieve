# S02.1 prepared dataset identity

`spirula_io::PreparedDataset` wraps an already parsed `ParsedDataset` in an
`Arc` and exposes a read-only `PreparedDatasetIdentity`. Its SHA-256 digest
binds the parsed format, camera tables, frame metadata and poses, observations,
split indices, scene transforms, point/track tables, and the full bytes of every
referenced image. The absolute dataset root is excluded, so relocating an
unchanged dataset keeps identity while changing a camera, split, transform,
point, or image content changes it.

Preparation hashes image files in bounded chunks and checks the shared
`CancelToken` before each read. It performs no GPU upload, pixel conversion, or
sampler mutation; those remain S02.2/S02.3 owners. `into_dataset` only succeeds
when no other read-only handle exists.

Focused evidence:

```text
cargo test -p spirula-io --test prepared_dataset --offline  # 3/3
cargo clippy -p spirula-io --all-targets --all-features --offline -- -D warnings
```

The current global feature remains P5-F02. This slice does not claim pixel
semantic parity, bounded streaming, or final training parity.
