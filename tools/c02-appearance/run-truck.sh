#!/bin/bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
runner="$script_dir/../c00-baseline/run.sh"
archive="${C02_EVIDENCE:?absolute evidence directory}"
baseline="${C02_BASELINE_BINARY:?frozen C01 Release}"
baseline_sha="${C02_BASELINE_SHA256:?frozen C01 SHA-256}"
candidate="${C02_BINARY:?frozen C02 Release}"
candidate_sha="${C02_SHA256:?frozen C02 SHA-256}"
: "${TRUCK_DATASET:?Truck dataset directory}"

mkdir -p "$archive"
identity="$archive/candidate.binary.sha256"
if [[ -e "$identity" ]]; then
    [[ "$(cut -d ' ' -f 1 "$identity")" == "$candidate_sha" ]]
else
    printf '%s  %s\n' "$candidate_sha" "$candidate" > "$identity"
fi

run() {
    local enabled="$1" executable="$2" sha="$3" directory="$4"
    shift 4
    local command=(env "SPIRULA_GPU_APPEARANCE_FORWARD=$enabled"
        "C00_RUN_DIR=$archive/$directory" "C00_BINARY=$executable" "C00_SHA256=$sha"
        bash "$runner" "$@")
    printf '%q ' "${command[@]}" >> "$archive/reproduce.sh"
    printf '\n' >> "$archive/reproduce.sh"
    "${command[@]}"
}

case "${1:-all}" in
    smoke | all)
        run 1 "$candidate" "$candidate_sha" smoke smoke
        [[ "${1:-all}" == all ]] || exit 0
        ;;
    paired) ;;
    *) exit 64 ;;
esac

before() { run 0 "$baseline" "$baseline_sha" paired-before one "before-off-$1" 0 300 default; }
after() { run 1 "$candidate" "$candidate_sha" paired-after one "after-off-$1" 0 300 default; }

before 1
after 1
after 2
before 2
before 3
after 3

node "$script_dir/../c01-rgb/summarize-truck.mjs" "$archive"
