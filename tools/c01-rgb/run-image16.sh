#!/bin/bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
current="$(cd "$script_dir/../.." && pwd)"
baseline="${C01_BASELINE_WORKTREE:?C00 worktree at a912054}"
dependencies="${C01_BASELINE_RELEASE_DEPS:?C00 Release dependency artifacts}"
archive="${C01_EVIDENCE:?measurement directory}"
module=crates/spirula-train/src/native_image16.rs

mkdir -p "$archive"
[[ "$(git -C "$baseline" rev-parse --short HEAD)" == a912054 ]]
git -C "$baseline" diff --exit-code HEAD -- "$module"
rustc -Vv > "$archive/image16-rustc.txt"
shasum -a 256 "$baseline/$module" "$current/$module" "$script_dir/image16-harness.rs" \
    > "$archive/image16-sources.sha256"

build_dir="$(mktemp -d "$archive/image16-build.XXXXXX")"
for version in baseline candidate; do
    destination="$build_dir/$version"
    source_tree="$baseline"
    flags=(--cfg baseline)
    if [[ "$version" == candidate ]]; then
        source_tree="$current"
        flags=(--cfg c01)
    fi
    mkdir "$destination"
    ln -s "$source_tree/$module" "$destination/native_image16.rs"
    cp "$script_dir/image16-harness.rs" "$destination/main.rs"
    half=( "$dependencies"/libhalf-*.rlib )
    core=( "$dependencies"/libspirula_core-*.rlib )
    sha=( "$dependencies"/libsha2-*.rlib )
    rustc --edition 2024 -C opt-level=3 -L "dependency=$dependencies" \
        --extern "half=${half[0]}" --extern "spirula_core=${core[0]}" \
        --extern "sha2=${sha[0]}" "${flags[@]}" "$destination/main.rs" \
        -o "$destination/image16-bench"
done
date '+%Y-%m-%d %T %z' > "$archive/image16-measured-at.txt"
shasum -a 256 "$build_dir"/{baseline,candidate}/image16-bench > "$archive/image16-binaries.sha256"
for iteration in 1 2 3; do
    order=(baseline candidate)
    if (( iteration % 2 == 0 )); then order=(candidate baseline); fi
    for version in "${order[@]}"; do
        "$build_dir/$version/image16-bench" > "$archive/image16-$version-$iteration.tsv"
    done
done
