#!/bin/bash
# CPU only. --verify reads an existing result and never dispatches a worker.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
source tools/ae0102/probe-identity.sh
probe=${1:?absolute build directory}
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
launch=$r7/launch.json
config=$r7/config.json
lock=$repo/tools/ae0102/r7-originals.sha256
# Bash 3.2 does not apply errexit to a failed [[ ... ]] command.
case $# in
    3|4)
        [[ $2 == "$r7" ]] || exit 2
        out=$3
        mode=${4---check}
        ;;
    5)
        # Older callers pass both filenames and a dataset. Treat them as assertions.
        [[ $2 == "$config" && $3 == "$launch" && -n $4 ]] || exit 2
        out=$5
        mode=--check
        ;;
    *) exit 2 ;;
esac
case "$mode" in --check|--verify|--preflight) ;; *) exit 2 ;; esac
[[ $probe = /* && $out = /* && $(cd "$r7" && pwd -P) == "$r7" ]] || exit 2
if [[ $mode == --check && ( -e $out || -L $out ) ]]; then exit 2; fi
verify_originals "$r7" "$lock" || exit 1
mapping=$(input_mapping "$r7") || exit 1
dataset=$(jq -er '.dataset_realpath' <<< "$mapping")
if [[ $# == 5 && $4 != "$dataset" ]]; then exit 2; fi
test "$(cat "$probe/cpp.source")" = '1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a e9c21062730752b832ee7434a0c8a36f4583ecf4'
source_id=$(git log -1 --format='%H %T')
test "$source_id" = "$(cat "$probe/rust.source")"
changes=$(git status --porcelain)
test -z "$changes"
for file in build.sha256 cpp.inputs; do
    shasum -a 256 -c "$probe/$file" >/dev/null
done
for src in crates/{spirula-render/src/{staged_observation,gpu_tiles},spirula-train/src/native_model_owner_step}.rs; do
    cmp "$src" "$probe/source/$src"
done
for src in capture.cpp capture.rs raw.rs raw_export.rs raw_verify.rs probe-interface.sh probe-identity.sh build-host.sh regress-interface.sh r7-originals.sha256 \
           build-observers.sh readback.h readback-test.cpp step-validator.rs supervisor.rs supervisor-tests.rs paired.rs first-step.sh review-cpu.sh regress-entry.sh regress-r7.sh record-audit-receipts.sh; do
    cmp "tools/ae0102/$src" "$probe/source/tools/ae0102/$src"
done
for name in capture-cpp capture-rust step-validator step-contract readback-test cpp.inputs rust.source cpp.source; do
    test "$(realpath "$probe/$name")" = "$probe/$name"
    grep -Fxq "$(sha "$probe/$name")  $probe/$name" "$probe/build.sha256"
done
if [[ $mode == --preflight ]]; then exit 0; fi
inputs=("$probe/build.sha256" "$launch" "$config" "$lock" "$r7"/{truck.sha256,input-config.json,000240.jpg})
if [[ $mode == --check ]]; then
    mkdir "$out"
    printf '%s\n' "$mapping" > "$out/input-mapping.json"
    shasum -a 256 "${inputs[@]}" > "$out/inputs.sha256"
else
    cmp "$out/input-mapping.json" - <<< "$mapping"
    shasum -a 256 "${inputs[@]}" | cmp - "$out/inputs.sha256"
fi
for side in cpp rust; do
    base=$out/$side/$side
    if [[ $mode == --check ]]; then
        input=$(jq -er --arg side "$side" '.probe_inputs[$side][0]' <<< "$mapping")
        echo "Running $side --check $input $dataset $out/$side"
        env -i HOME=/Users/tfjiang PATH=/usr/bin:/bin LC_ALL=C \
            "$probe/capture-$side" --check "$input" "$dataset" "$out/$side"
    fi
    for suffix in S0 S1 delta optimizer loss event; do test ! -e "$base.$suffix"; done
    cmp "$base.bin" "$r7/$side.bin"
    # Archived Rust RGB predates the decoder repair. Pin both sides to C++ bytes.
    cmp "$base.rgb" "$r7/cpp.rgb"
    jq -e --slurpfile prior "$r7/$side-sampler.json" --slurpfile rust "$r7/rust-sampler.json" \
        --arg sha "$(sha "$base.rgb")" --arg side "$side" --arg dataset "$dataset" '
        . as $live | $prior[0] as $ref | $rust[0] as $mapping |
        ($mapping.frames[] | select(.index == $mapping.delivered)) as $frame |
        .mode == "check" and .count == 136029 and has("requested_seed") and .requested_seed == null and
        .seed == 42 and .draws == 986 and (.order | length) == 219 and
        all($ref | keys[]; $live[.] == $ref[.]) and
        .issued == .order[0] and .completed == .issued and .delivered == .completed and
        .dataset == $dataset and .frame_path == ($dataset + "/images/" + $frame.name) and
        .frame_contract_check == {frame_index:.delivered,frame_id:$frame.image_id,frame_name:$frame.name,
            frame_width:$frame.size[0],frame_height:$frame.size[1],frame_rgb_sha256:$sha} and
        (if $side == "cpp" then .dequeued == .issued and .cursor == 50 and .workers == 1 and .prefetch == 4 and
            .frames[.delivered].name == $frame.name and .production_entry == "TrainerSession::training_data_config"
        else .production_entry == "ConfiguredNativeTrainRequest+NativeTrainingWorker" end)' "$base-interface.json" >/dev/null
    if [[ $side == rust ]]; then
        cmp "$base-schedule.txt" "$r7/rust-schedule.txt"
        "$probe/step-validator" cpu-plan "$out/rust"
        jq -e --slurpfile plan "$base-plan.json" '
            ($plan|length)==1 and .requested_fused==true and .requested_split==true and
            .quantization_level==1 and .plan_digest==$plan[0].digest and
            .plan_digest=="6c5c648af49c3e7c7e540d42bd44649c8785ec3735edb3329b56fcd50c63ad20" and
            .prepared_digest==$plan[0].dataset.dataset_id and
            $plan[0].gpu.backend=="noop" and $plan[0].gpu.adapter_name=="host-test" and
            (has("staged_gpu") or has("queued_projection") | not)' "$base-interface.json" >/dev/null
    fi
    jq '{seed,draws,issued,dequeued,completed,delivered,frame_contract_check}' "$base-interface.json"
done
cmp "$out/cpp/cpp.bin" "$out/rust/rust.bin"
cmp "$out/cpp/cpp.rgb" "$out/rust/rust.rgb"
jq -e --slurpfile cpp "$out/cpp/cpp-interface.json" '
    .order300 == $cpp[0].order300 and (.order300|length)==300 and
    (.order300[:219]|unique|length)==219 and (.order300[219:]|unique|length)==81 and
    (.order300[:219]|sort)==(.frames|map(.name)|sort) and
    (.order300[219:] - .order300[:219]|length)==0' "$out/rust/rust-interface.json" >/dev/null
echo 'R7 CPU interface verified, training steps 0'
