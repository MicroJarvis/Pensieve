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
test "$(grep -c '^Running ' "$work/interface.log")" = 2
grep -Fxq 'R7 CPU interface verified, training steps 0' "$work/interface.log"
grep -Fxq 'CPU rejection regression passed' "$work/negative.log"
grep -q '^test result: ok. 1 passed; 0 failed' "$work/event.log"
test "$(grep -c '^rejected ' "$work/negative.log")" = 36
test "$(grep -c '^dual rejection ' "$work/regress.log")" = 28
grep -Fxq 'relocation, isolated failure and retry passed' "$work/regress.log"
grep -q '^test result: ok. 2 passed; 0 failed' "$work/contract.log"
grep -Fxq 'R7 isolated step contract passed' "$work/contract.log"
jq -e '.paired_step.status == "blocked" and (.paired_step.missing|length)==12' \
    "$work/regress/ae0102/state-summary.json" >/dev/null
files=("$build"/{build.sha256,cpp.inputs,cpp.source,rust.source,capture-cpp,capture-rust,step-validator,step-contract}
       "$cpu"/{inputs.sha256,input-mapping.json,cpp/cpp{.bin,.rgb,-interface.json},rust/rust{.bin,.rgb,-interface.json,-schedule.txt}}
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
# Only the independent reviewer provisions trust and signs the exact receipt.
review=/Users/tfjiang/Projects/ae0102-r7/review
test "$(realpath "$work/review.sha256")" = "$work/review.sha256"
test "$(cat "$work/entry.status")" = 0
test "$(grep -c '^rejected ' "$work/entry-results.log")" = 26
shasum -a 256 "$receipt" "$work/entry.status" "$work/entry-results.log" | cmp - "$work/review.sha256"
/usr/bin/ssh-keygen -Y verify -f "$review/allowed_signers" -I item-122 -n ae0102-r7-first-step \
    -s "$work/review.sha256.sig" < "$work/review.sha256"
if [[ $mode == --review ]]; then exit 0; fi
if [[ $side == cpp ]]; then
    mkdir "$work/attempt"
else
    test "$(realpath "$work/attempt")" = "$work/attempt"
    "$build/step-validator" cpp "$work"
fi
# Exclusive one-use claim survives any subsequent error or interrupted step.
mkdir "$out.claim"
