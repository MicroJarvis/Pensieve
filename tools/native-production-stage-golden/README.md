# Offline TrainerSession production-stage observations

This development tool observes the pinned production session. Rust runtime and
ordinary tests never execute this Python/C++ toolchain. The scope, stage meaning,
noise evidence and remaining S00 gates are in the
[contract](../../docs/phase-5/production-stage-oracle.md).

Use an admitted [fresh CMake receipt](../s00-oracle/README.md), with its source
alias, dependencies and toolchain still present. Both output directories must be
new and external to the workspace and their respective input bundle:

```sh
python3 -B tools/native-production-stage-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<external-parent>/new capture with spaces'
python3 -B tools/native-production-stage-golden/repackage.py \
  --capture '<external-parent>/new capture with spaces' \
  --out '<external-parent>/new package with spaces'
cargo test -p spirula-io --test production_oracle
cargo test -p spirula-xtask --test production_oracle
cargo run -p spirula-xtask -- verify
```

The builder checks the original receipt before/after capture. It uses compile-db
argv to recompile four original engine translation units with exported symbol
renames only, then substitutes those objects and the observer entry in the real
production link. EngineTrainStep and TrainerCore remain original. The setup
interposer changes only DataManagerConfig.seed; original algorithms, shaders,
configuration macros and execution order remain in production. All commands,
object/binary/input hashes and raw stage/checkpoint files stay external.

Each of seed42-a, seed42-b and seed7 starts a fresh process. The checked-in recipe
uses six iterations, four 8x8 cameras, capacity16, CPU/B1, FP32 and nonfused
optimization; bilateral grid and PPISP remain enabled. Bin16 is explicit so
readback timing does not choose an automatic bin profile. These observations
include two real growths, but do not constitute default configuration parity or
complete deterministic replay.

The packager copies observed bytes, parses the actual NPY checkpoint layout,
rejects nonfinite normal tensors, and emits an immutable contiguous blob with
per-segment and whole-file identities. It calculates diagnostic same-seed noise;
it does not manufacture goldens with Rust output or accept those values as Rust
tolerances. Existing outputs and nested/workspace output paths are refused;
partial failed directories remain available for diagnosis. This direct offline
capture is not the earlier atomic publication protocol for host observations.
Only reviewed final payloads are copied into fixtures and indexed in the root
fixture manifest. Tool source changes require fresh capture/repackaging as
applicable, with the source fingerprints updated from actual evidence.
