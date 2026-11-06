# Reference config admission observer

The observer calls the pinned production `spirula::train_config_unsupported` and
preset/resolve APIs. The builder verifies the existing fresh CMake receipt before
and after linking this new entry object against its complete production object
set. It never recompiles/copies the trainer algorithm or modifies the base build.

```sh
python3 -B tools/native-config-admission-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<existing-external-parent>/new observer with spaces'
```

`--root` must be absent and outside the workspace/base; failures retain its private
build evidence. The final `fixture.json` retains raw guard decisions and source,
object, binary and base receipt identities. `evidence.json` additionally records
actual argv/logs and local paths. These build/evidence roots are distinct from the
published S00.2 step observer captures. Normal Rust tests read only the checked-in
small fixture, and verify its observer/generator hashes without invoking C++.

The 63 cases cover the common Vulkan host guard, each learned-score conjunct and
controls, invalid first-error precedence, and the hidden academic preset's default
rejection and explicit opacity repair. The [contract](../../docs/phase-5/reference-config-admission.md)
keeps this scope separate from the full 251-field/branch ledger and executable
strategy support.
