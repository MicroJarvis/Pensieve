#!/bin/bash
# CPU-only probe interface gate. It does not open a device and only validates
# that each probe reaches its real production constructor with the frozen R7
# recipe, source dataset and resolved seed identity.
set -euo pipefail
probe=${1:?probe build directory}
cpp_config=${2:?C++ config}
rust_config=${3:?Rust config/report}
dataset=${4:?dataset}
out=${5:?fresh output}
mkdir "$out"
mkdir "$out/cpp" "$out/rust"
"$probe/capture-cpp" --check "$cpp_config" "$dataset" "$out/cpp"
"$probe/capture-rust" --check "$rust_config" "$dataset" "$out/rust"
jq -e '.mode == "check" and .count == 136029 and .production_entry == "TrainerSession::setup_engine+train_step"' \
    "$out/cpp/cpp-interface.json" >/dev/null
jq -e '.mode == "check" and .count == 136029 and .seed == 42 and .production_entry == "NativeTrainingWorker::try_new+execute_step(Gpu)" and (.frame_contract_check.frame_index | type) == "number" and (.frame_contract_check.frame_id | type) == "number" and (.frame_contract_check.frame_name | type) == "string" and (.frame_contract_check.frame_rgb_sha256 | length) == 64 and .frame_contract_check.frame_width == 979 and .frame_contract_check.frame_height == 546' \
    "$out/rust/rust-interface.json" >/dev/null
test ! -e "$out/cpp/cpp.S0" -a ! -e "$out/rust/rust.S0"
echo 'production probe CPU/interface gate passed (GPU count 0)'
