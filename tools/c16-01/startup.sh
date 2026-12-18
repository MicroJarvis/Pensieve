#!/bin/bash
# C16.01 only. Stop both production programs at startup. Keep every capture separate.
set -euo pipefail
set -C
[[ $# == 1 ]] || { echo 'expected one new absolute output directory' >&2; exit 2; }
tools=tools/c16-01
archive="$(pwd -P)/artifacts/c16-01"
run=$1
truck="$archive/truck"
fixture=fixtures/oracle/seed-config-step-v1/quality/default.json
bash "$tools/check.sh" init "$run" "$truck"

# Link the read-only request inspection to this build's unique Release libraries.
libs=()
for name in spirula_application spirula_cli spirula_core spirula_io; do
    files=(target/release/deps/lib"$name"-*.rlib)
    [[ ${#files[@]} == 1 && -f ${files[0]} ]]
    libs+=(--extern "$name=${files[0]}")
done
rustc --edition=2024 "$tools/probe.rs" -L dependency=target/release/deps \
    "${libs[@]}" -o "$run/probe"
env_args=()
rust=()
cpp=()
while IFS= read -r arg; do env_args+=("$arg"); done < "$run/environment.txt"
while IFS= read -r arg; do rust+=("$arg"); done < "$run/rust.argv"
while IFS= read -r arg; do cpp+=("$arg"); done < "$run/cpp.argv"

if env -i "${env_args[@]}" "$run/probe" "${rust[@]:1}" > "$run/report" 2> "$run/probe.jsonl"; then
    jq -es 'length==3 and .[0].event=="SetupAdmitted" and .[1].event=="Started" and
        .[2]=={event:"Cancelled",after_steps:0}' "$run/probe.jsonl"
else
    rc=$?
    cat "$run/probe.jsonl" >&2
    exit "$rc"
fi
head -1 "$run/report" > "$run/effective.txt"
tail -n +3 "$run/report" | cmp - "$run/frames.tsv"
echo 'Rust release libraries: seed 42, interval 8, matching prepared digest and 251 frame rows'
jq -e --arg dir "$run" --slurpfile base "$fixture" '
    . == ($base[0] + {max_world_size:infinite, outlier_threshold:infinite,
        output_dir_prefix:$dir, output_dir_name:"rust", disable_viewer:true,
        max_steps:30000, eval_mode:"interval", schema_version:1,
        image_color_gamut:"Rec.709", splat_color_gamut:"Rec.709",
        image_color_is_linear:false, splat_color_is_linear:false,
        exif_orientation:"none", warp_spherical_to_pinhole:false})
' "$run/effective.txt"
echo 'Rust effective config: 252 fields match'

# The regular C++ log reports counts. Its built-in, separate camera dump exits
# before setup and supplies ordered training paths for comparison.
env -i "${env_args[@]}" SS_DUMP_CAMERAS="$run/cameras.json" "${cpp[@]}" \
    > "$run/cameras.stdout" 2> "$run/cameras.stderr"
jq -e '.num_cameras == 219 and .num_points == 136029 and
    (.widths | unique == [979]) and (.heights | unique == [546])' "$run/cameras.json"
jq -r '.image_filenames[]' "$run/cameras.json" | \
    cmp - <(awk -v dir="$truck/images/" '$1=="train"{print dir $5}' "$run/frames.tsv")
awk -F/ '$2 ~ /jpg$/ {print $2}' "$tools/truck.sha256" > "$run/all.txt"
jq -r '.image_filenames[] | split("/")[-1]' "$run/cameras.json" > "$run/train.txt"
comm -23 "$run/all.txt" "$run/train.txt" > "$run/eval.txt"
awk '$1=="eval"{print $5}' "$run/frames.tsv" | cmp - "$run/eval.txt"
[[ $(/sbin/sha256 -q "$run/eval.txt") == bede9218fd3291b7fedf622429bbb8fd0324d6868866c897ef4b1bd14c4a631e ]]
echo 'C++ camera dump: 219 train, 32 held out by ordered complement'

# Only signal our child. Refuse to continue if the executable or stop point differs.
child=
trap 'if [[ -n $child ]]; then kill -TERM "$child" 2>/dev/null || true; fi' EXIT
for side in rust cpp; do
    bash "$tools/check.sh" check "$run"
    command_args=("${rust[@]}")
    if [[ $side == cpp ]]; then command_args=("${cpp[@]}"); fi
    env -i "${env_args[@]}" "${command_args[@]}" > "$run/$side.stdout" 2> "$run/$side.stderr" &
    child=$!
    deadline=$((SECONDS + 20))
    while [[ $(ps -p "$child" -o comm=) != "${command_args[0]}" ]]; do
        kill -0 "$child"
        [[ $SECONDS -lt $deadline ]]
    done
    ps -p "$child" -o pid=,comm=
    if [[ $side == rust ]]; then
        until rg -Fq '"event":"Started"' "$run/rust.stdout"; do
            kill -0 "$child"
            [[ $SECONDS -lt $deadline ]]
            sleep 0.005
        done
        kill -INT "$child"
    else
        # TrainerCore.cpp writes config and scene transform before seeding.
        until [[ -e $run/cpp/scene_transform.json ]]; do
            kill -0 "$child"
            [[ $SECONDS -lt $deadline ]]
            sleep 0.002
        done
        kill -TERM "$child"
    fi
    while kill -0 "$child" 2>/dev/null; do
        [[ $SECONDS -lt $deadline ]]
        sleep 0.01
    done
    rc=0
    wait "$child" || rc=$?
    child=
    echo "$side exit $rc"
    if [[ $side == rust ]]; then
        [[ $rc == 130 ]]
        jq -es 'length==3 and .[0].event=="SetupAdmitted" and
            .[0].allowed_host_bytes==4294967296 and .[0].allowed_device_bytes==4294967296 and
            .[1].event=="Started" and .[1].mode=="Gpu" and .[1].max_steps==30000 and
            .[2]=={event:"Cancelled",after_steps:0}' "$run/rust.stdout"
        cmp <(sed -n '2p' "$run/rust.stdout") <(sed -n '2p' "$run/probe.jsonl")
        echo 'Rust CLI: matching Started, cancelled at zero commits'
    else
        [[ $rc == 143 ]]
        find "$run/cpp" -mindepth 1 -print | LC_ALL=C sort | \
            cmp - <(printf '%s\n' "$run/cpp/config.json" "$run/cpp/scene_transform.json")
        jq -e --arg dir "$run" --arg truck "$truck" --slurpfile base "$fixture" '
            . == ($base[0] + {max_world_size:infinite, outlier_threshold:infinite,
                output_dir_prefix:$dir, output_dir_name:"cpp", disable_viewer:true,
                max_steps:30000, eval_mode:"interval", preset:"3dgs", data:$truck,
                apply_loss_for_mask:false, roi_region:"off"})
        ' "$run/cpp/config.json"
        echo 'C++ effective config: 252 fields match'
    fi
done
shasum -a 256 "${rust[0]}" "${cpp[0]}" "$run/frames.tsv" "$run/config.json" \
    "$run/effective.txt" "$run/cpp/config.json" "$run/environment.txt" "$run"/*.argv
