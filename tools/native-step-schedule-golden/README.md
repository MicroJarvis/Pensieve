# Original TrainerCore step-schedule oracle

Compiles unmodified archived `TrainerCore.cpp` with the exact
`compile_commands.json` flags (plus `-ffunction-sections -fdata-sections`),
links the observer with `-dead_strip`, and calls
`spirula::build_step_config` / `scheduled_lr` directly. No algorithm
reimplementation and no reference source edits.

Uses own root `/private/tmp/spirula-native-step-schedule-oracle` (git archive of
pin `9a24f099…`, 1837 files). The shared recapture build is read-only for
generated headers and compile flags — never reconfigured by this tool.
`--compile-build` is an explicit read-only input. All source includes/macros are
remapped to the tool's own verified archive; the actual compiler dependency file
binds consumed source/generated/SDK headers. Effective compile/link argv and
compile database/CMake cache hashes are recorded, rather than assuming the old
build's headers are still pinned.

```sh
export SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio
python3 tools/native-step-schedule-golden/build.py \
  --root /private/tmp/spirula-native-step-schedule-oracle --reuse \
  --compile-build /private/tmp/spirula-native-optim-recapture/build \
  --out fixtures/train-optim/native-step-schedule.json
```
