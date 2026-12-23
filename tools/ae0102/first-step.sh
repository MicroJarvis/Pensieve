#!/bin/bash
# Both native executables invoke this pinned gate before device initialization.
set -euo pipefail
repo=$1
build=$2
mode=$3
side=$4
exe=$5
input=$6
dataset=$7
out=$8
cd "$repo"
work=$(dirname "$build")
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
cpu=$work/interface
receipt=$work/cpu.sha256
case $side in
    cpp) test "$input" = "$r7/config.json" ;;
    rust) test "$input" = "$r7/launch.json" ;;
    *) exit 2 ;;
esac
test "$build" = "$work/build"
test "$exe" = "$build/capture-$side"
test "$out" = "$work/attempt/$side"
test "$(realpath "$exe")" = "$exe"
test "$(realpath "$cpu")" = "$cpu"
test "$(git rev-parse --show-toplevel)" = "$repo"
test "$(git branch --show-current)" = sukie91/ae0102-reference
source_id=$(git log -1 --format='%H %T')
test "$source_id" = "$(cat "$build/rust.source")"
test "$source_id" = "$(git log -1 --format='%H %T' origin/sukie91/ae0102-reference)"
changes=$(git status --porcelain)
test -z "$changes"
# Recheck both deliveries, schedule, inventory, sources and binaries offline.
bash tools/ae0102/probe-interface.sh "$build" "$r7" "$cpu" --verify >/dev/null
jq -e --arg dataset "$dataset" '.dataset_realpath == $dataset' "$cpu/input-mapping.json" >/dev/null
for log in interface negative event regress contract; do
    test "$(cat "$work/$log.status")" = 0
done
# Optional standalone receipts are accepted only when they explicitly pass.
# Their hashes are bound into attempt/run.json and each side's event.
for receipt in entry.status resource.status; do
    if [[ -f "$work/$receipt" ]]; then
        test "$(tr -d '[:space:]' < "$work/$receipt")" = 0
    fi
done
if [[ -f "$work/release-artifact-summary.sha256" ]]; then
    shasum -a 256 -c "$work/release-artifact-summary.sha256" >/dev/null
fi
test "$(grep -c '^Running ' "$work/interface.log")" = 2
grep -Fxq 'R7 CPU interface verified, training steps 0' "$work/interface.log"
grep -Fxq 'CPU rejection regression passed' "$work/negative.log"
grep -q '^test result: ok. 1 passed; 0 failed' "$work/event.log"
test "$(grep -c '^rejected ' "$work/negative.log")" = 36
test "$(grep -c '^dual rejection ' "$work/regress.log")" = 28
grep -Fxq 'relocation, isolated failure and retry passed' "$work/regress.log"
grep -q '^test result: ok. 14 passed; 0 failed; 1 ignored' "$work/contract.log"
grep -Fxq 'R7 isolated step contract passed' "$work/contract.log"
jq -e '.paired_step.status == "blocked" and (.paired_step.missing|length)==12' \
    "$work/regress/ae0102/state-summary.json" >/dev/null
files=("$build"/{build.sha256,cpp.inputs,cpp.source,rust.source,capture-cpp,capture-rust,step-validator,step-contract,readback-test}
       "$cpu"/{inputs.sha256,input-mapping.json,cpp/cpp{.bin,.rgb,-interface.json},rust/rust{.bin,.rgb,-interface.json,-schedule.txt,-plan.json}}
       "$work"/{interface,negative,event,regress,contract}.{status,log}
       "$work"/regress/ae0102/{identity,recomputation-evidence,state-summary}.json
       "$r7"/{launch.json,config.json,truck.sha256,input-config.json,000240.jpg,r7-plan.json}
       "$(dirname "$r7")/r7-originals.sha256")
for file in "${files[@]}"; do test "$(realpath "$file")" = "$file"; done
if [[ $mode == --seal ]]; then
    set -C
    shasum -a 256 "${files[@]}" > "$receipt"
    exit 0
fi
test "$(realpath "$receipt")" = "$receipt"
shasum -a 256 "${files[@]}" | cmp - "$receipt"
case $mode in
    --preflight) echo "$side CPU gates passed before dispatch"; exit 0 ;;
    --capture|--review) ;;
    *) exit 2 ;;
esac
# Issue #84 policy revision removes review.sha256, review.sha256.sig and
# allowed_signers as mandatory gates for this reproducible candidate.
# CPU, identity, entry, resource, frame and completion gates remain active.
if [[ $mode == --review ]]; then exit 0; fi
# Keep the native probe as the validator's direct parent. Only a living
# supervisor may supply the per-child grant via the inherited stdin pipe.
exec "$build/step-validator" "admit-$side" "$work"
