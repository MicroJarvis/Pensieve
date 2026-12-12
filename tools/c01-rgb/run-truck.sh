#!/bin/bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
runner="$script_dir/../c00-baseline/run.sh"
archive="${C01_EVIDENCE:?diagnostic directory}"
baseline="${C01_BASELINE_BINARY:?frozen C00 Release}"
baseline_sha="${C01_BASELINE_SHA256:?frozen C00 SHA-256}"
candidate="${C01_BINARY:?frozen C01 Release}"
candidate_sha="${C01_SHA256:?frozen C01 SHA-256}"
: "${TRUCK_DATASET:?Truck dataset directory}"

mkdir -p "$archive"
printf '%s  %s\n' "$candidate_sha" "$candidate" > "$archive/candidate.binary.sha256"
env C00_RUN_DIR="$archive/smoke" C00_BINARY="$candidate" C00_SHA256="$candidate_sha" \
    bash "$runner" smoke

before() {
    env C00_RUN_DIR="$archive/paired-before" C00_BINARY="$baseline" C00_SHA256="$baseline_sha" \
        bash "$runner" one "before-off-$1" 0 300 default
}

after() {
    env C00_RUN_DIR="$archive/paired-after" C00_BINARY="$candidate" C00_SHA256="$candidate_sha" \
        bash "$runner" one "after-off-$1" 0 300 default
}

before 1
after 1
after 2
before 2
before 3
after 3

node "$script_dir/summarize-truck.mjs" "$archive"
