# Offline production sampler state

Observe the actual engine-owned DataManager in the six-step production session;
compare its complete MT19937-64 continuation with the existing Rust uniform
sampler. Scope and remaining S00 gates are in the
[contract](../../docs/phase-5/production-rng-state.md).

```sh
python3 -B tools/native-production-rng-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<existing-external-parent>/new capture with spaces'
python3 -B tools/native-production-rng-golden/repackage.py \
  --capture '<existing-external-parent>/new capture with spaces' \
  --out '<existing-external-parent>/new-rng.json'
cargo test -p spirula-io --test production_rng --test native_uniform_schedule
cargo test -p spirula-xtask --test production_oracle
cargo run -p spirula-xtask -- verify
```

Use the same admitted fresh CMake receipt as the production-stage observer. This
builder reuses its symbol-renamed original engine units and entry through source
includes/imports, rather than copying their algorithms. It additionally compiles
`data_manager.cpp`, a wrapper that includes the exact original DataManager.cpp
and appends one read-only observer function. `-fno-access-control` lets that
function read the actual private implementation with no class/header edits,
layout changes, casts, or alternate sampler. A control compiles the original TU
with and without the flag and requires byte-identical objects. Actual objects,
depfiles, commands, source/input/binary hashes and receipt checks are retained.

The wrapper reads the current manager under its sampling mutex, after setup and
before/after each managed step. It serializes the live standard engine, restores
a clone with the standard extraction operator, and compares 624 outputs of two
clones. Only the first eight outputs are recorded as a small independent check;
the live RNG is never drawn. The full 312-word standard stream, schedule, group
order, cursor and issued count are retained at all 36 boundaries across three
fresh processes. This is the CPU/B1/uniform/no-validation profile; it does not
inspect a live DISK queue, resolve all random sources or introduce a product
checkpoint format.

The packager preserves raw JSON text and its byte count/hash, verifies actual
recipe/effective config/input against the existing production-stage fixture,
and emits one bounded JSON artifact. It never reconstructs schedules or RNG
state. Rust separately replays the existing uniform sampler and compares 624
future outputs at each boundary. Ordinary Rust verification never executes
Python/C++ or this native toolchain. Both output paths must be new and external
to the workspace and their input bundle. Failed outputs remain for diagnosis;
this direct offline builder is not the host atomic-publication protocol.
