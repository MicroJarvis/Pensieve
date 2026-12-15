#!/bin/bash
set -euo pipefail
: "${C00_RUN_DIR:?absolute fresh directory}" "${C00_BINARY:?release binary}" "${C00_SHA256:?frozen sha}" "${TRUCK_DATASET:?Truck}"
mkdir -p "$C00_RUN_DIR"
# Keep inherited experiment flags out of every launch, including xctrace.
run() {
    local name=$1 timing=$2 steps=$3
    shift 3
    local args=(one "$name" "$timing" "$steps" default)
    if [[ $name == metal-4 ]]; then args=(trace); fi
    /usr/bin/env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" \
        C00_RUN_DIR="$C00_RUN_DIR" C00_BINARY="$C00_BINARY" C00_SHA256="$C00_SHA256" \
        TRUCK_DATASET="$TRUCK_DATASET" WGPU_BACKEND=metal SPIRULA_REQUIRE_RENDER_GPU=1 \
        SPIRULA_GPU_STAGE_TIMING="$timing" "$@" /bin/bash -c '
            set -euo pipefail
            /usr/bin/jq -nS "env | with_entries(select(.key | test(\"^(SPIRULA_|WGPU_)\")))" > "$C00_RUN_DIR/$1.env.json"
            shift
            exec /bin/bash tools/c00-baseline/run.sh "$@"
        ' c12 "$name" "${args[@]}"
}
for timing in 0 1; do
    mode=off
    if [[ $timing == 1 ]]; then mode=on; fi
    run default-$mode "$timing" 8
    run device-$mode "$timing" 8 SPIRULA_GPU_Q1_CHAIN=1 SPIRULA_GPU_APPEARANCE_VJP=save
    run replay-$mode "$timing" 8 SPIRULA_GPU_Q1_CHAIN=1 SPIRULA_GPU_APPEARANCE_VJP=replay
    run legacy-$mode "$timing" 8 SPIRULA_GPU_Q1_CHAIN=0 SPIRULA_GPU_APPEARANCE_VJP=0
done
run staged-off 0 2 SPIRULA_RESIDENT_LEVEL1=0
run metal-4 1 4
node tools/c00-baseline/check-path.mjs "$C00_RUN_DIR" --c13
ruby tools/c00-baseline/metal.rb "$C00_RUN_DIR" | tee "$C00_RUN_DIR/metal-summary.tsv"
