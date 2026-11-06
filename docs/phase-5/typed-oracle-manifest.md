# S00.3 strict typed oracle manifest

The checked-in `fixtures/oracle/seed-config-step-v1` bundle is an offline
repackaging of the pinned host observations. `manifest.json` binds the raw
configuration, seed and step observations to each typed payload by size and
SHA-256. The original observation files remain under `raw/`; the six seed
arrays are little-endian `f32` binaries with explicit C-order shape, byte
stride, units and WXYZ quaternion order.

`spirula_io::oracle_manifest::OracleBundle` admits the complete metadata before
opening payloads. It applies checked arithmetic and hard limits to JSON size,
file count, total bytes, tensor rank and element count, rejects duplicate IDs,
unknown fields, path escapes and symlink components, and rechecks payload size
and hash on every read. A seed record keeps source count, selected distinct
count, valid count and capacity separate; the checker verifies the reference
`min_init`/`cap_max`/repeat/preallocation policy and the `ColorBasis` SH/SB
layout. Step records use `step-00` … `step-26`, preserving four observations
whose source label is `slr_exact_boundaries`.

Standard manifest JSON is parsed with the strict serde codec and the core token
parser, so duplicate keys, NaN and Infinity are rejected. The reference config
codec is parsed token by token: only positive numeric `Infinity` at
`outlier_threshold` and `max_world_size` is represented as the typed
`{"$float":"positive-infinity"}` sentinel. Ordinary strings containing
`Infinity`, `-Infinity` or `NaN` remain strings; negative Infinity, NaN, a
nested sentinel, and an unlisted field are rejected. Raw bytes are compared to
the source observation before normalization, and the typed value round-trips
back to the same sentinel semantics.

The normal fixture gate checks the bundle. Seed initialization, strategy
admission and native step tests consume it while retaining the legacy fixtures
and their compatibility tests. The bundle is a host-observation profile; it
does not close S00.5 production tensors, S00.6 session RNG control or S00.7
replay, and P5-F02 remains `当前`.

Generation is explicit and offline:

```sh
SPIRULA_REFERENCE_REPO=/path/to/pinned/worktree \
  bash tools/strategy-golden/build.sh --qualities > /tmp/qualities.json
python3 -B tools/s00-oracle/repackage_seed_bundle.py \
  --qualities /tmp/qualities.json \
  --out fixtures/oracle/seed-config-step-v1
```

The Rust gate never executes Python or the C++ reference.

Validation at code/FF tip `255a18a`: required-GPU verify **9/9 (444.0 s)**,
287 fixture files and 9 format checks. A later explicit deterministic repackaging
matched all 175 bundle files byte for byte; manifest SHA-256 is
`5f35d607173153d287071ebefc4e5ac411dd3eef5bce31dab7a99e2f77cc8a9f`.
Hard caps are 512 KiB manifest, 256 KiB per payload, 2 MiB total payload,
256 files, 65,536 tensor elements, rank 4 and JSON nesting 32. Lower caller
budgets are honored. Reading assumes a private directory without hostile
concurrent mutation; it is not a filesystem lock or authenticated signature.
