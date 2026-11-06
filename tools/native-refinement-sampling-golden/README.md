# Original refinement sampling capture

Offline macOS/Vulkan/MoltenVK tool, using the same admitted fresh CMake bundle
as the [production stage observer](../native-production-stage-golden/README.md).
Scope and numeric gates: [contract](../../docs/phase-5/refinement-sampling.md).

```sh
python3 -B tools/native-refinement-sampling-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<existing-external-parent>/new capture with spaces'
python3 -B tools/native-refinement-sampling-golden/repackage.py \
  --capture '<existing-external-parent>/new capture with spaces' \
  --out '<existing-external-parent>/new-sampling.json'
cargo test -p spirula-io --test refinement_sampling
cargo test -p spirula-train --test refinement_sampling -- --nocapture
cargo test -p spirula-xtask --test production_oracle
cargo run -p spirula-xtask -- verify
```

`backend.cpp` includes the admitted original Vulkan `Densify.cpp`, renaming
only the exported LAS-add function and its `sort_pairs` calls. Forwarders read
the original weight buffer, sort input/output and selected donor prefix; every
original call executes once. The actual original shaders, stable radix sort,
selection, split and state migration stay in the admitted objects. No shader,
algorithm or reference file is rewritten. The original backend object lives in
a static archive: the observer object precedes that archive at link time, so
the original Densify member is not extracted. The archive itself is untouched.
The original TU is separately recompiled and must match the admitted object.

The entry includes the unchanged stage observer. Its real TrainerSession runs
six steps, including two revised growth draws. Only after the full production
checkpoint and stage capture does the reset forwarding boundary run five
additional probes through the original internal `wswr_sample`. Those probes
cover zero keys/ties, mask/eligibility shortfall, zero seed, 257 and 513 sources,
high-bit/all-bit seeds, and block/lane hashing. They are operator observations,
not extra production training branches or a modified training strategy.

Raw sampling JSON remains raw text in the packaged fixture, with byte/hash
identity. Recipe, effective config, source count and input files must match the
existing production fixture; actual committed frame/count traces are retained.
All commands, depfiles, control/original/observed object hashes, binary, original
stage tensors and checkpoint files stay in the external capture. Base receipt
is checked before and after. The ordinary Rust gate never runs native tools.

Both outputs must be new and external to the workspace and input bundle.
Failed directories remain for diagnosis. This direct offline builder does not
implement the separate host observer atomic-publication protocol, and the
added synchronous observations are not training performance measurements.
