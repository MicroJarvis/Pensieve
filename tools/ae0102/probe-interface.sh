#!/bin/bash
# CPU-only production interface gate. It validates identities before either probe starts.
set -euo pipefail
probe=${1:?probe build directory}; cpp_config=${2:?R7 C++ config}; rust_launch=${3:?R7 launch.json}; dataset=${4:?dataset from R7 config.data}; out=${5:?fresh output}
r7=$(cd "$(dirname "$cpp_config")" && pwd -P); originals=$(dirname "$r7"); lock=$originals/r7-originals.sha256
[[ "$out" = /* && ! -e "$out" ]] || { echo 'output must be fresh and absolute' >&2; exit 2; }
test "$cpp_config" = "$r7/config.json"; test "$rust_launch" = "$r7/launch.json"
test "$(shasum -a 256 "$cpp_config" | cut -d' ' -f1)" = 996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a
test "$(shasum -a 256 "$rust_launch" | cut -d' ' -f1)" = c1cf456d9566fb1da9e86ee2742281d5f4b0085c0d24b08cf40504912bdc22
(cd "$originals" && shasum -a 256 -c "$lock" >/dev/null)
config_dataset=$(jq -er '.data' "$cpp_config"); launch_cpp_dataset=$(jq -er '.cpp[4]' "$rust_launch"); launch_rust_dataset=$(jq -er '.rust[3]' "$rust_launch")
test "$config_dataset" = "$dataset"; test "$launch_cpp_dataset" = "$dataset"; test "$launch_rust_dataset" = "$dataset"
jq -e '(.cpp[4] == .rust[3]) and ((.cpp + .rust) | all(startswith("--seed") | not))' "$rust_launch" >/dev/null
(cd "$dataset" && shasum -a 256 -c "$r7/truck.sha256" >/dev/null)
test "$(cat "$probe/cpp.source")" = '1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a e9c21062730752b832ee7434a0c8a36f4583ecf4'
read -r rust_commit rust_tree < "$probe/rust.source"; test "$(git log -1 --format='%H %T' "$rust_commit")" = "$rust_commit $rust_tree"; test -z "$(git status --porcelain)"
for file in build.sha256 cpp.inputs; do shasum -a 256 -c "$probe/$file" >/dev/null; done
mkdir "$out"
env -i HOME=${HOME:-/Users/tfjiang} PATH=/usr/bin:/bin LC_ALL=C "$probe/capture-cpp" --check "$cpp_config" "$dataset" "$out/cpp"
env -i HOME=${HOME:-/Users/tfjiang} PATH=/usr/bin:/bin LC_ALL=C "$probe/capture-rust" --check "$rust_launch" "$dataset" "$out/rust"
for side in cpp rust; do jq -e --argfile expected "$r7/$side-sampler.json" '(.mode == "check" and .count == 136029 and .seed == 42 and .requested_seed == null and .draws == $expected.draws and .order == $expected.order and .grouped == $expected.grouped and .workers == $expected.workers and .prefetch == $expected.prefetch and .frame_contract_check.frame_id == $expected.image_id and .frame_contract_check.frame_name == "000240.jpg" and .frame_contract_check.frame_width == 979 and .frame_contract_check.frame_height == 546 and (.frame_contract_check.frame_rgb_sha256|length)==64)' "$out/$side/$side-interface.json" >/dev/null; done
cmp "$out/cpp/cpp.bin" "$r7/cpp.bin"; cmp "$out/rust/rust.bin" "$r7/rust.bin"; cmp "$out/cpp/cpp.rgb" "$r7/cpp.rgb"; cmp "$out/rust/rust.rgb" "$r7/cpp.rgb"
test "$(jq -r .frame_contract_check.frame_id "$out/cpp/cpp-interface.json")" = "$(jq -r .frame_contract_check.frame_id "$out/rust/rust-interface.json")"; test "$(jq -r .frame_contract_check.frame_name "$out/cpp/cpp-interface.json")" = "$(jq -r .frame_contract_check.frame_name "$out/rust/rust-interface.json")"; test ! -e "$out/cpp/cpp.S0" -a ! -e "$out/rust/rust.S0"
echo 'production probe CPU/interface gate passed (GPU count 0)'
