# S00 offline oracle tools

`reference_build.py` constructs a fresh pinned CMake production CLI and links
the existing [step-config observer](../native-step-schedule-golden/README.md)
against its actual production objects/libraries. It replaces only Main.cpp.o
with the observer entry object; no trainer/engine/shader algorithm is copied.
This is optional development tooling, never a Rust application dependency.

Initial profile: macOS arm64, Release, headless Vulkan / static MoltenVK,
SAM/SfM/backend-tests disabled, OpenMP selected explicitly. It deliberately
rejects reuse; each build starts with an absent external bundle directory.

```sh
SPIRULA_REFERENCE_REPO=<pinned-checkout-or-worktree> \
python3 -B tools/s00-oracle/reference_build.py build \
  --root '<fresh-external-parent>/bundle with spaces' \
  --ninja <ninja> --slangc <slangc-2026.12.1> \
  --moltenvk-dir <MoltenVK-1.4.2-package> --openmp-root <libomp> --jobs 8

python3 -B tools/s00-oracle/reference_build.py check \
  --root '<external-parent>/bundle with spaces' \
  --binary '<external-parent>/bundle with spaces/observer'
```

Both commands use the shared Rust source gate. All build/compile/link commands
use argv lists, never shell interpolation. The pinned shader discover tool
cannot represent whitespace in dependency paths, so CMake uses an explicitly
recorded, uniquely created `/private/tmp` source alias pointing to the canonical
owned checkout. Both alias and canonical roots must still identify this source;
keep the alias with the bundle. The original C++ checkout is read-only.

Receipt `spirula.reference_build.v1` retains canonical source identity,
CMake cache/configuration/compile database, actual production object set,
Ninja commands/dependencies/inputs, all SPIR-V blobs and embedding TU,
observer source/object/link command, CLI/observer hashes, version and raw output.
The observer's 27 cases must equal the existing fixture before receipt creation.
Exact CLI version is an additional consistency check, not the source proof.

External tools/dependency packages are hashed before/after the build, together
with the compiler's actual include closure, Ninja's explicit link inputs and
tool versions. System framework/runtime identity uses the recorded OS/SDK;
this is not a hash of the full operating-system image. Source,
build and inventory file links that escape the owned tree fail. The two pinned
stamp-less source-lint nodes are the only absent Ninja inputs accepted.
Hashing streams 1 MiB chunks; a single file is limited to 2 GiB, each inventory
to 8 GiB and receipt JSON to 16 MiB, checked before payload reads. These bounds
do not describe native compiler/linker memory or peak process RSS.

`check` runs no reference executable. It rejects a missing receipt, wrong source,
cache root, compile source, substituted object/binary, missing shader, unexpected
object, undeclared dependency, changed tool/dependency or wrong selected binary.
Receipt integrity is relative to this trusted fresh builder and retained receipt;
it is not a signature, hostile-machine attestation or a filesystem lock.

```sh
python3 -B -m unittest discover -s tools/s00-oracle -p test_reference_build.py -v
cargo run -p spirula-xtask -- verify
```

The receipt regression is an explicit tooling check; the normal Rust gate does
not require Python or build/run C++. Native builds and shader execution are separate:
this observer exercises production host step-config functions, not GPU training.
The host capture/publication path below covers S00.2 for this observer; typed
production tensor manifests/coverage, RNG control,
healthy production tensors and replay remain open. See the
[source contract](../../docs/phase-5/reference-source-identity.md).

The admitted production host observer now has a separate bounded capture and
no-replace publication entry:

```sh
cargo run -p spirula-xtask -- oracle-capture --build '<admitted-bundle>' \
  --out '<existing-external-parent>/capture with spaces'
cargo run -p spirula-xtask -- oracle-check --capture '<external-parent>/capture with spaces'
```

It checks this receipt before/after execution, retains bounded raw stdout/stderr
and complete receipt, verifies an exclusive sibling staging directory, then uses
the package tool's NOREPLACE primitive. Existing/racing destinations survive;
failures name the retained private staging. This host file manifest is separate
from S00.3 typed tensors. See [capture contract](../../docs/phase-5/safe-oracle-capture.md).

`field_ledger.py` uses the system libclang C API and the admitted production
compile/link inventory to index typed `TrainConfig` member expressions, including
functions and enclosing controls. `repackage_field_ledger.py` joins that capture
with the config observations, reviewed Rust source seams and explicit planned
owner groups. The normal Rust fixture gate verifies the checked-in source spans
and source/consumer inventory without libclang/Python/C++ execution. This is a
[scoped source inventory](../../docs/phase-5/reference-field-ledger.md), not runtime
branch coverage or completion of S00.4.
