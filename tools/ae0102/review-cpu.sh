#!/bin/bash
# A fresh workspace has build/ only. No capture command is issued here.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
work=${1:?absolute CPU review directory}
build=$work/build
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
source tools/ae0102/probe-identity.sh
dataset=$(resolve_dataset "$r7/config.json" "$r7/launch.json")
test "$(realpath "$build")" = "$build"
test ! -e "$work/cpu.sha256"
test ! -e "$work/attempt"
run() {
    local name=$1 status=0
    shift
    test ! -e "$work/$name.status"
    "$@" > "$work/$name.log" 2>&1 || status=$?
    echo "$status" > "$work/$name.status"
    test "$status" = 0
}
run interface bash tools/ae0102/probe-interface.sh "$build" "$r7" "$work/interface" --check
run negative bash tools/ae0102/regress-interface.sh "$build" "$work/interface" "$work/negative"
run event cargo test --locked --offline -p spirula-train --lib cpu_event_contract_first_delivery_consumes_the_issued_payload_once
grep -q '^test result: ok. 1 passed; 0 failed' "$work/event.log"
run regress bash tools/ae0102/regress-r7.sh "$(dirname "$r7")" "$work/regress" "$work/replay"
run contract "$build/step-contract"
grep -q 'test result: ok. 10 passed; 0 failed; 1 ignored' "$work/contract.log"
echo 'R7 isolated step contract passed' >> "$work/contract.log"
bash tools/ae0102/first-step.sh "$PWD" "$build" --seal cpp "$build/capture-cpp" \
    "$r7/config.json" "$dataset" "$work/attempt/cpp"
for side in cpp rust; do
    input=$r7/config.json
    if [[ $side == rust ]]; then input=$r7/launch.json; fi
    "$build/capture-$side" --preflight "$input" "$dataset" "$work/attempt/$side"
done
test ! -e "$work/attempt"
