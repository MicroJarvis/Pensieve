#!/bin/bash
# One clean R7 production build. All generated sources and objects stay outside Git.
set -euo pipefail
out=${1:?fresh absolute build directory}
cpp=${AE0102_CPP:?independently restored R7 candidate}
r7=${AE0102_ORIGINALS:?structured originals root}/r7
repo=$(git rev-parse --show-toplevel)
cd "$repo"
source tools/ae0102/probe-identity.sh
[[ $r7 == /Users/tfjiang/Projects/ae0102-r7/originals/r7 ]] || exit 2
verify_originals "$r7" "$repo/tools/ae0102/r7-originals.sha256" || exit 1
check_source() {
    test "$(git -C "$cpp" log -1 --format='%H %T %P')" = '1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a e9c21062730752b832ee7434a0c8a36f4583ecf4 9a24f09927944a795e7ba1bd8243a625bf419479'
    test -z "$(git -C "$cpp" status --porcelain --ignored)"
    test ! -e "$cpp/.git/objects/info/alternates"
    test -z "$(git status --porcelain)"
}
check_source
case "$out" in /*) ;; *) exit 2 ;; esac
mkdir "$out"
out=$(cd "$out" && pwd -P)
case "$out/" in "$repo/"*|"$cpp/"*) exit 2 ;; esac
# Build only the committed Rust sources, including the external probe units.
git log -1 --format='%H %T' > "$out/rust.source"
git -C "$cpp" log -1 --format='%H %T' > "$out/cpp.source"
mkdir "$out/source"
git archive HEAD | tar -x -C "$out/source"
cd "$out/source"
test "$(shasum -a 256 "$r7/build.sh" | cut -d' ' -f1)" = 9755b1838f39078f4d3e4bea82604adee5bf218a3def09db0cc15fcd973329bc
release="$out/release"
bash "$r7/build.sh" "$cpp" "$release" > "$out/build.log" 2>&1
grep -Fx "CMAKE_HOME_DIRECTORY:INTERNAL=$cpp" "$release/CMakeCache.txt"
grep -Fx 'CMAKE_BUILD_TYPE:STRING=Release' "$release/CMakeCache.txt"
# Same two read-only taps as the archived R7 observer, plus actual job dequeue.
awk '
/\+\+_train_sched_cursor;/ {print "    if (_issued == 0) first_issue = spec.at(0).picks.at(0);"}
/job.step_q->push/ {print "        if (first_complete < 0) first_complete = job.step->subs.at(0)->indices.at(0);"}
{print}
' "$cpp/src/data/DataManager.cpp" > "$out/observed.inc"
test "$(shasum -a 256 "$out/observed.inc" | cut -d' ' -f1)" = 4c35607ad28b783411edb995006f98ea4e382a48fee46d4569c9caf6f66490b0
awk '{print} /while \(_q_rgb->pop\(job\)\)/ {print "        if (first_dequeue < 0) first_dequeue = job.ds_index;"}' \
    "$out/observed.inc" > "$out/r7-observed.inc"
mvk=$(awk '/libMoltenVK.a$/ && $1 == "4dc79d300904e9584f06cf2ad1b927d53add9486183e306ab020c9eae0824f87" {print $2}' "$out/build.log")
test -f "$mvk"
objects="$release/CMakeFiles/csrc_portable.dir/src"
inputs=()
while IFS= read -r object; do
    [[ $object == */DataManager.cpp.o || $object == */EngineOptim.cpp.o ]] || inputs+=("$object")
done < <(find "$objects" -type f -name '*.o' | LC_ALL=C sort)
inputs+=("$release"/libss_{dense,i18n,backend_vulkan,license}.a /opt/homebrew/opt/libomp/lib/libomp.a "$mvk")
flags=(-DSS_BACKEND_VULKAN -DSS_DEFAULT_LANG=en -DSS_SOURCE_ROOT=\""$cpp"\" \
    -I"$cpp/src" -I"$release" -I"$out" -I"${mvk%/static/*}/include" -isystem /opt/homebrew/opt/libomp/include \
    -O3 -DNDEBUG -std=gnu++17 -arch arm64 -fmacro-prefix-map="$cpp/"= \
    -Wno-sign-compare -Xclang -fopenmp -fno-access-control)
source tools/ae0102/build-observers.sh
/usr/bin/c++ -O2 -std=c++17 tools/ae0102/readback-test.cpp -o "$out/readback-test"
inputs=("$out/observed-optim.o" "$out/observed-loss.o" "${inputs[@]}")
shasum -a 256 "${inputs[@]}" > "$out/cpp.inputs"
/usr/bin/c++ "${flags[@]}" -MMD -MF "$out/capture.d" -c tools/ae0102/capture.cpp -o "$out/capture.o"
/usr/bin/c++ -arch arm64 -Wl,-dead_strip -Wl,-map,"$out/capture.map" "$out/capture.o" "${inputs[@]}" \
    -framework Metal -framework Foundation -framework QuartzCore -framework IOSurface -framework IOKit \
    -framework CoreGraphics -framework AppKit -framework CoreFoundation -o "$out/capture-cpp"
grep -Fq "$cpp/src/app/TrainerCore.h" "$out/capture.d"
grep -Fq "$out/r7-observed.inc" "$out/capture.d"
for name in app/TrainerCore engine/EngineDataManager engine/EngineTrainStep; do
    grep -Fq "$objects/$name.cpp.o" "$out/capture.map"
done
for unit in optim loss; do grep -Fq "$out/observed-$unit.o" "$out/capture.map"; done
if grep -Fq -e '/data/DataManager.cpp.o' -e '/engine/EngineOptim.cpp.o' -e '(PerPixelLoss.cpp.o)' "$out/capture.map"; then exit 1; fi
otool -L "$out/capture-cpp" > "$out/linkage"
if grep -i 'libvulkan\|MoltenVK' "$out/linkage"; then exit 1; fi
export R7_SOURCE="$(cat "$out/rust.source")"
CARGO_TARGET_DIR="$out/build" cargo build --release --offline --locked -p spirula-cli -p spirula-train --features spirula-train/staged-observation \
    --message-format=json > "$out/cargo.jsonl"
args=()
while read -r name lib; do
    args+=(-L "dependency=$(dirname "$lib")")
    case "$name" in
        libc|spirula_cli|spirula_application|spirula_train|spirula_io|spirula_core|spirula_gpu|serde_json|nalgebra|sha2)
            args+=(--extern "$name=$lib") ;;
    esac
done < <(jq -r 'select(.reason=="compiler-artifact") | .target.name as $n | .filenames[] | select(endswith(".rlib") or endswith(".dylib")) | "\($n) \(.)"' "$out/cargo.jsonl")
rustc --edition 2024 -O "${args[@]}" tools/ae0102/capture.rs -o "$out/capture-rust"
rustc --edition 2024 -O "${args[@]}" tools/ae0102/step-validator.rs -o "$out/step-validator"
rustc --edition 2024 -O --test "${args[@]}" tools/ae0102/step-validator.rs -o "$out/step-contract"
cd "$repo"
check_source
test "$(git log -1 --format='%H %T')" = "$(cat "$out/rust.source")"
shasum -a 256 "$out"/{cpp.source,rust.source,cpp.inputs,build.log,readback-test,step-validator,step-contract,r7-build.h,observed-optim.cpp,observed-loss.cpp,capture.d,capture.map,capture.o,linkage,observed.inc,r7-observed.inc,cargo.jsonl,capture-cpp,capture-rust,release/spirula,build/release/spirula} \
    "$out/source"/tools/ae0102/{capture.cpp,capture.rs,raw.rs,raw_export.rs,raw_verify.rs,readback.h,readback-test.cpp,step-validator.rs,supervisor.rs,supervisor-tests.rs,paired.rs,first-step.sh,build-observers.sh,build-host.sh,review-cpu.sh,regress-entry.sh,regress-r7.sh,record-audit-receipts.sh,probe-interface.sh,probe-identity.sh,regress-interface.sh,r7-originals.sha256} \
    "$out/source/crates"/{spirula-render/src/{staged_observation,gpu_tiles},spirula-train/src/native_model_owner_step}.rs \
    "$cpp"/src/{app/TrainerCore,data/DataManager,engine/EngineDataManager}.cpp > "$out/build.sha256"
