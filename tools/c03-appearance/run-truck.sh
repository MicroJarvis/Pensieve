#!/bin/bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
runner="$script_dir/../c00-baseline/run.sh"
archive="${C03_EVIDENCE:?absolute evidence directory}"
baseline="${C03_BASELINE_BINARY:?frozen C02 Release}"
baseline_sha="${C03_BASELINE_SHA256:?frozen C02 SHA-256}"
candidate="${C03_BINARY:?frozen C03 Release}"
candidate_sha="${C03_SHA256:?frozen C03 SHA-256}"
: "${TRUCK_DATASET:?Truck dataset directory}"
mkdir -p "$archive"
printf '%s  %s\n' "$candidate_sha" "$candidate" > "$archive/candidate.binary.sha256"

run() {
    local policy="$1" directory="$2" executable="$3" sha="$4"
    shift 4
    local command=(env SPIRULA_GPU_APPEARANCE_FORWARD=1 "SPIRULA_GPU_APPEARANCE_VJP=$policy"
        "C00_RUN_DIR=$archive/$directory" "C00_BINARY=$executable" "C00_SHA256=$sha"
        bash "$runner" "$@")
    printf '%q ' "${command[@]}" >> "$archive/reproduce.sh"
    printf '\n' >> "$archive/reproduce.sh"
    "${command[@]}"
}

run save smoke-save "$candidate" "$candidate_sha" smoke
run replay smoke "$candidate" "$candidate_sha" smoke
for directory in smoke-save smoke; do
    for steps in 4 48; do
        log=after-smoke
        [[ "$steps" == 4 ]] || log=after-48
        [[ "$(grep -c ' stage=appearance_backward calls=4 ' "$archive/$directory/$log.stderr")" == "$steps" ]]
    done
done

before() { run "" paired-before "$baseline" "$baseline_sha" one "before-off-$1" 0 300 default; }
after() { run replay paired-after "$candidate" "$candidate_sha" one "after-off-$1" 0 300 default; }

before 1
after 1
after 2
before 2
before 3
after 3
node "$script_dir/../c01-rgb/summarize-truck.mjs" "$archive" --include-save-smoke
