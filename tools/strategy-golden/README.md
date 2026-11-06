# Configuration expansion oracle (P5-F02 / S01.1)

The offline adapter calls pinned `train_apply_preset`, `train_resolve_macros`,
and `train_config_json_pairs`. It compiles the five headers exported by
`git archive` at `9a24f09927944a795e7ba1bd8243a625bf419479`; it never uses
or modifies live reference sources, and is not a Rust runtime dependency.

```sh
SPIRULA_REFERENCE_REPO=/path/to/spirula-studio \
  bash tools/strategy-golden/build.sh > fixtures/config/strategy-expansion.json
cargo test -p spirula-train --test s01_strategy_admission
```

The fixture records all 251 effective fields for eight reachable presets,
both with defaults and with five explicit overrides. `academic-baseline`
is hidden from the preset listing but accepted by the production CLI.
JSON strings preserve the reference codec's positive-infinity tokens.
The Rust test parses both codecs and compares canonical typed configurations.
This proves these sixteen expansion cases, not training execution or every
macro/resume/GUI-edit combination. The generator uses no GPU.


`build.sh --qualities` additionally captures the five named `3dgs` quality defaults
(default/low/medium/high/ultra) through the same pinned production API. It preserves
the original JSON bytes, including the reference codec's positive `Infinity` tokens;
the typed bundle repackager performs no global text substitution.
