#!/bin/bash
set -euo pipefail

run_dir="${C00_RUN_DIR:?absolute evidence directory}"
dataset="${TRUCK_DATASET:?Truck dataset directory}"
binary="${C00_BINARY:?frozen Release binary}"
sha="${C00_SHA256:?frozen Release SHA-256}"
mode="${1:?smoke, million, trace, baseline, paired, or one}"
mkdir -p "$run_dir"

verify_binary() {
    [[ "$(shasum -a 256 "$binary" | cut -d ' ' -f 1)" == "$sha" ]]
}

if [[ "$mode" != baseline ]]; then
    verify_binary
    if [[ -e "$run_dir/final.binary.sha256" ]]; then
        [[ "$(cut -d ' ' -f 1 "$run_dir/final.binary.sha256")" == "$sha" ]]
    else
        printf '%s  %s\n' "$sha" "$binary" > "$run_dir/final.binary.sha256"
    fi
fi

config() {
    local name="$1" scenario="$2"
    if [[ "$scenario" == million* ]]; then
        jq --arg dir "$run_dir" --arg name "$name" --arg scenario "$scenario" \
            '.output_dir_prefix=$dir | .output_dir_name=$name
            | if $scenario=="million-noise" then .noise_lr=160 | .noise_lr_final=1.6 else . end' \
            "${C00_MILLION_CONFIG:?T03 configuration with a million-row initial PLY}"
    else
        jq -n --arg dir "$run_dir" --arg name "$name" \
            --arg scenario "$scenario" \
            '{schema_version:1,preset:"3dgs",quality:"medium",output_dir_prefix:$dir,
              output_dir_name:$name,max_steps:30000,disable_viewer:true}
             | if $scenario=="ordinary" then .noise_lr=0 | .noise_lr_final=0 | .refine_every=0 else . end'
    fi
}

run() {
    local name="$1" timing="$2" steps="$3" scenario="$4"
    local status=0
    local eval=(--eval-mode interval --eval-interval 8)
    [[ "$scenario" != million* ]] || eval=(--eval-mode all)
    [[ ! -e "$run_dir/$name.jsonl" && ! -e "$run_dir/$name" ]] || return 1
    verify_binary
    printf '%s  %s\n' "$sha" "$binary" > "$run_dir/$name.binary.sha256"
    config "$name" "$scenario" > "$run_dir/$name.config.json"
    local command=(env "SPIRULA_GPU_STAGE_TIMING=$timing" SPIRULA_REQUIRE_RENDER_GPU=1
        /usr/bin/time -l "$binary" train --dataset "$dataset" --steps "$steps" --seed 42
        --config "$run_dir/$name.config.json" "${eval[@]}" --memory-budget-mib 4096)
    printf '%q ' "${command[@]}" > "$run_dir/$name.command"
    printf '\n' >> "$run_dir/$name.command"
    "${command[@]}" > "$run_dir/$name.jsonl" 2> "$run_dir/$name.stderr" || status=$?
    printf '%s\n' "$status" > "$run_dir/$name.exit"
    verify_binary
    return "$status"
}

case "$mode" in
    smoke)
        run after-smoke 1 4 default
        run after-48 1 48 default
        ;;
    million)
        run million-normal 1 4 million-normal
        run million-noise 1 4 million-noise
        ;;
    trace)
        name=metal-4
        verify_binary
        printf '%s  %s\n' "$sha" "$binary" > "$run_dir/$name.binary.sha256"
        config "$name" default > "$run_dir/$name.config.json"
        command=(xcrun xctrace record --template 'Metal System Trace' --no-prompt
            --output "$run_dir/$name.trace" --target-stdout "$run_dir/$name.jsonl"
            --env SPIRULA_GPU_STAGE_TIMING=1 --env SPIRULA_REQUIRE_RENDER_GPU=1
            --launch -- "$binary" train --dataset "$dataset" --steps 4 --seed 42
            --config "$run_dir/$name.config.json" --eval-mode interval --eval-interval 8
            --memory-budget-mib 4096)
        printf '%q ' "${command[@]}" > "$run_dir/$name.command"
        printf '\n' >> "$run_dir/$name.command"
        "${command[@]}" > "$run_dir/$name.xctrace.log" 2>&1
        verify_binary
        for schema in metal-gpu-intervals metal-gpu-state-intervals \
            metal-application-command-buffer-submissions metal-resource-allocations; do
            xcrun xctrace export --input "$run_dir/$name.trace" \
                --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$schema\"]" \
                > "$run_dir/$schema.xml"
        done
        ;;
    baseline)
        for rep in 1 2 3; do run "before-off-$rep" 0 300 default; done
        ;;
    paired)
        for rep in 1 2 3; do
            if (( rep % 2 == 0 )); then
                run "after-on-$rep" 1 300 default
                run "after-off-$rep" 0 300 default
            else
                run "after-off-$rep" 0 300 default
                run "after-on-$rep" 1 300 default
            fi
        done
        ;;
    one)
        run "${2:?name}" "${3:?timing flag}" "${4:?step count}" "${5:?scenario}"
        ;;
    *) exit 64 ;;
esac
