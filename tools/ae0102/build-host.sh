#!/bin/bash
# Run from the reviewed workspace root. Outputs only to an isolated build root.
set -euo pipefail
out=${1:?fresh build directory}
archive=${AE0102_C16:?}
cpp="$archive/cpp"
release="$archive/release"
test "$(git -C "$cpp" rev-parse HEAD)" = 9a24f09927944a795e7ba1bd8243a625bf419479
test -z "$(git -C "$cpp" status --porcelain)"
mvk_root=${AE0102_MOLTENVK_ROOT:-/Users/tfjiang/Projects/ae0102-r7/MoltenVK-1.4.2-macos}
mvk="$mvk_root/MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a"
mvk_include="$mvk_root/MoltenVK/include"
test -f "$mvk"
test -f "$mvk_include/vulkan/vulkan.h"
# The frozen C++ production binary uses the pinned MoltenVK static archive.
# Linking the Homebrew loader here selects a separate ICD and can fail during
# bilagrid SPIR-V translation before the production entry reaches train_step.
mkdir -p "$out"
objects="$release/CMakeFiles/csrc_portable.dir/src"
inputs=("$objects"/{checkpoint,core,data,data/parsers,external}/*.o "$release"/libss_{dense,i18n,backend_vulkan}.a /opt/homebrew/opt/libomp/lib/libomp.a)
trainer="$objects/app/TrainerCore.cpp.o"
shasum -a 256 "$trainer" > "$out/trainer.inputs"
shasum -a 256 "${inputs[@]}" > "$out/cpp.inputs"
flags=(-DSS_BACKEND_VULKAN -DSS_DEFAULT_LANG=en -DSS_SOURCE_ROOT=\""$cpp"\" \
    -I"$cpp/src" -I"$release" -I"$mvk_include" -isystem /opt/homebrew/opt/libomp/include \
    -O3 -DNDEBUG -std=gnu++17 -arch arm64 -fmacro-prefix-map="$cpp/"= \
    -Wno-sign-compare -Xclang -fopenmp -Wl,-dead_strip)
vulkan_link=("$mvk" -framework Metal -framework Foundation -framework QuartzCore \
    -framework IOSurface -framework IOKit -framework CoreGraphics -framework AppKit)
/usr/bin/c++ "${flags[@]}" tools/ae0102/observe.cpp \
    "${inputs[@]}" "${vulkan_link[@]}" -framework CoreFoundation -o "$out/observe-cpp"
sampler_inputs=()
for file in "${inputs[@]}"; do
    [[ $file = */DataManager.cpp.o ]] || sampler_inputs+=("$file")
done
/usr/bin/c++ "${flags[@]}" -fno-access-control tools/ae0102/sampler.cpp "$trainer" \
    "${sampler_inputs[@]}" "${vulkan_link[@]}" -framework CoreFoundation -o "$out/sampler-cpp"
/usr/bin/c++ "${flags[@]}" -fno-access-control tools/ae0102/capture.cpp \
    "${sampler_inputs[@]}" "${vulkan_link[@]}" -framework CoreFoundation -o "$out/capture-cpp"
CARGO_TARGET_DIR="$out/build" cargo build --release --offline --locked -p spirula-train \
    --message-format=json > "$out/cargo.jsonl"
args=()
while read -r name lib; do
    args+=(-L "dependency=$(dirname "$lib")")
    case "$name" in
        spirula_train|spirula_io|spirula_core|spirula_gpu|serde_json|nalgebra) args+=(--extern "$name=$lib") ;;
    esac
done < <(jq -r 'select(.reason=="compiler-artifact") | .target.name as $n | .filenames[] | select(endswith(".rlib") or endswith(".dylib")) | "\($n) \(.)"' "$out/cargo.jsonl")
rustc --edition 2024 -O "${args[@]}" tools/ae0102/observe.rs -o "$out/observe-rust"
rustc --edition 2024 -O "${args[@]}" tools/ae0102/sampler.rs -o "$out/sampler-rust"
rustc --edition 2024 -O "${args[@]}" tools/ae0102/compare.rs -o "$out/compare"
rustc --edition 2024 -O "${args[@]}" tools/ae0102/capture.rs -o "$out/capture-rust"
