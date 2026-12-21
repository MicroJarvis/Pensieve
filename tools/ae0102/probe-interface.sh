#!/bin/bash
set -euo pipefail
probe=${1:?probe build directory}; cpp_config=${2:?R7 C++ config}; rust_launch=${3:?R7 launch.json}; dataset=${4:?Truck dataset}; out=${5:?fresh output}
r7=$(cd "$(dirname "$cpp_config")" && pwd -P); originals=$(dirname "$r7")
[[ "$out" = /* && ! -e "$out" ]] || exit 2
test "$(shasum -a 256 "$r7/config.json" | cut -d' ' -f1)" = "$(shasum -a 256 "$cpp_config" | cut -d' ' -f1)"
test "$(shasum -a 256 "$r7/launch.json" | cut -d' ' -f1)" = "$(shasum -a 256 "$rust_launch" | cut -d' ' -f1)"
( cd "$originals" && shasum -a 256 -c r7-originals.sha256 >/dev/null )
( cd "$dataset" && shasum -a 256 -c "$r7/truck.sha256" >/dev/null )
mkdir "$out" "$out/cpp" "$out/rust"
env -i HOME=${HOME:-/Users/tfjiang} PATH=/usr/bin:/bin LC_ALL=C "$probe/capture-cpp" --check "$cpp_config" "$dataset" "$out/cpp"
env -i HOME=${HOME:-/Users/tfjiang} PATH=/usr/bin:/bin LC_ALL=C "$probe/capture-rust" --check "$rust_launch" "$dataset" "$out/rust"
for side in cpp rust; do jq -e --argfile e "$r7/$side-sampler.json" '(.seed == 42 and .requested_seed == null and .draws == $e.draws and .order == $e.order and .grouped == $e.grouped and .workers == $e.workers and .prefetch == $e.prefetch and .frame_contract_check.frame_id == $e.image_id and .frame_contract_check.frame_name == "000240.jpg" and .frame_contract_check.frame_width == 979 and .frame_contract_check.frame_height == 546 and (.frame_contract_check.frame_rgb_sha256|length)==64)' "$out/$side/${side}-interface.json" >/dev/null; done
cpp=$(jq -r .frame_contract_check.frame_rgb_sha256 "$out/cpp/cpp-interface.json"); rust=$(jq -r .frame_contract_check.frame_rgb_sha256 "$out/rust/rust-interface.json"); test "$cpp" = "$rust"; test "$(jq -r .frame_contract_check.frame_id "$out/cpp/cpp-interface.json")" = "$(jq -r .frame_contract_check.frame_id "$out/rust/rust-interface.json")"; test ! -e "$out/cpp/cpp.S0" -a ! -e "$out/rust/rust.S0"
echo 'production probe CPU/interface gate passed (GPU count 0)'
