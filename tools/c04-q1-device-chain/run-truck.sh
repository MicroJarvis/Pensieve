#!/bin/bash
set -euo pipefail

archive="${C04_RUN_DIR:?absolute evidence directory}"
dataset="${TRUCK_DATASET:?Truck dataset directory}"
binary="${C04_BINARY:?frozen Release binary}"
sha="${C04_SHA256:?frozen Release SHA-256}"
mkdir -p "$archive"

run() {
    local policy="$1" enabled="$2" steps="$3" repeat="$4" timing="$5"
    local name="${policy}-q1-${enabled}-${steps}-${repeat}"
    local config="$archive/$name.config.json"
    local result=0
    [[ ! -e "$archive/$name.jsonl" && ! -e "$archive/$name" ]]
    [[ "$(shasum -a 256 "$binary" | cut -d ' ' -f 1)" == "$sha" ]]
    jq -n --arg archive "$archive" --arg name "$name" \
        '{schema_version:1,preset:"3dgs",quality:"medium",output_dir_prefix:$archive,
          output_dir_name:$name,max_steps:30000,disable_viewer:true}' > "$config"
    local command=(env "SPIRULA_GPU_Q1_CHAIN=$enabled" "SPIRULA_GPU_APPEARANCE_VJP=$policy"
        "SPIRULA_GPU_STAGE_TIMING=$timing" SPIRULA_REQUIRE_RENDER_GPU=1 /usr/bin/time -l
        "$binary" train --dataset "$dataset" --steps "$steps" --seed 42 --config "$config"
        --eval-mode interval --eval-interval 8 --memory-budget-mib 4096)
    printf '%q ' "${command[@]}" > "$archive/$name.command"
    printf '\n' >> "$archive/$name.command"
    printf '%s  %s\n' "$sha" "$binary" > "$archive/$name.binary.sha256"
    "${command[@]}" > "$archive/$name.jsonl" 2> "$archive/$name.stderr" || result=$?
    printf '%s\n' "$result" > "$archive/$name.exit"
    [[ "$(shasum -a 256 "$binary" | cut -d ' ' -f 1)" == "$sha" ]]
    printf '%s %s\n' "$name" "$result"
    (( result == 0 ))
    jq -es --argjson steps "$steps" \
        '[.[] | select(.event == "StepCommitted")] | length == $steps' "$archive/$name.jsonl" >/dev/null
    if (( timing && enabled )); then
        local stage
        for stage in appearance_import_loss appearance_export_raster; do
            [[ "$(awk -v stage="$stage" '$3 == ("stage=" stage) { hits++ } END {print hits+0}' \
                "$archive/$name.stderr")" == "$((steps - 1))" ]]
        done
    fi
}

case "${1:?smoke, paired, or profile}" in
    smoke)
        for steps in 4 48; do
            run save 0 "$steps" 1 1
            run save 1 "$steps" 1 1
            run replay 1 "$steps" 1 1
            run replay 0 "$steps" 1 1
        done
        ;;
    paired)
        for repeat in 1 2 3; do
            if (( repeat % 2 )); then
                run save 0 300 "$repeat" 0
                run save 1 300 "$repeat" 0
                run replay 0 300 "$repeat" 0
                run replay 1 300 "$repeat" 0
            else
                run replay 1 300 "$repeat" 0
                run replay 0 300 "$repeat" 0
                run save 1 300 "$repeat" 0
                run save 0 300 "$repeat" 0
            fi
        done
        ;;
    profile)
        run save 0 300 profile 1
        run save 1 300 profile 1
        run replay 1 300 profile 1
        run replay 0 300 profile 1
        ;;
    *) exit 64 ;;
esac
