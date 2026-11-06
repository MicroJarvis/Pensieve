# Native session resolution admission observer

Offline-only probe of the pinned production `TrainerSession::check_config()`.
It records 91 enable/disable, automatic/manual, integer/range/order and common
guard precedence cases. It neither copies the parser nor sets up a dataset/GPU.

```sh
python3 -B tools/native-session-resolution-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<existing-external-parent>/new observer with spaces'
```

The profile reuses the admitted production compile/link inventory and replaces
only Main.cpp.o. It checks the receipt before/after, creates an exclusive external
directory, and retains source/object/binary/argv/raw evidence. The portable
fixture carries hashes; machine paths stay in external evidence. A missing
parent or an existing output fails. Ordinary Rust verification never invokes
this script. See the [scope and acceptance](../../docs/phase-5/reference-session-resolution.md).
