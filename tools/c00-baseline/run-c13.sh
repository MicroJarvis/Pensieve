#!/bin/bash
# C13 paired Release runs. Profiler runs are never included in the timed samples.
set -euo pipefail
: "${C13_BASE:?baseline binary}" "${C00_BINARY:?candidate binary}" "${TRUCK_DATASET:?Truck}" "${C00_RUN_DIR:?new directory}"
mkdir "$C00_RUN_DIR"
root=$C00_RUN_DIR
for recipe in base default device replay; do
    binary=$C00_BINARY
    if [[ $recipe == base ]]; then binary=$C13_BASE; fi
    mkdir "$root/$recipe"
    shasum -a 256 "$binary" > "$root/$recipe/final.binary.sha256"
done
run() {
    local recipe=$1 steps=$2 timing=$3 rep=$4
    local output="$root/$recipe" name="n$2-p$3-r$4" binary=$C00_BINARY
    local flags=()
    if [[ $recipe == base ]]; then binary=$C13_BASE; fi
    if [[ $recipe == device ]]; then flags=(SPIRULA_GPU_Q1_CHAIN=1 SPIRULA_GPU_APPEARANCE_VJP=save); fi
    if [[ $recipe == replay ]]; then flags=(SPIRULA_GPU_Q1_CHAIN=1 SPIRULA_GPU_APPEARANCE_VJP=replay); fi
    echo "$(date +%s) $recipe $name" >> "$root/order.txt"
    env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" \
        TRUCK_DATASET="$TRUCK_DATASET" C00_RUN_DIR="$output" C00_BINARY="$binary" \
        C00_SHA256="$(cut -d' ' -f1 "$output/final.binary.sha256")" WGPU_BACKEND=metal \
        SPIRULA_REQUIRE_RENDER_GPU=1 SPIRULA_GPU_STAGE_TIMING="$timing" "${flags[@]+"${flags[@]}"}" \
        /bin/bash -ec 'jq -nS "env | with_entries(select(.key | test(\"^(SPIRULA_|WGPU_)\")))" > "$C00_RUN_DIR/$1.env.json"; exec /bin/bash tools/c00-baseline/run.sh one "$@"' c13 "$name" "$timing" "$steps" default
}
for steps in 4 48 300; do
    for rep in 1 2 3; do
        if [[ $rep == 2 ]]; then order=(replay device default base); else order=(base default device replay); fi
        for recipe in "${order[@]}"; do run "$recipe" "$steps" 0 "$rep"; done
    done
    for recipe in base default device replay; do run "$recipe" "$steps" 1 1; done
done
