#!/bin/bash
# Private unsigned CPU review only. Always restore the candidate receipt before
# proceeding to the next mutation. Neither probe may create an attempt.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
work=$1
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
source tools/ae0102/probe-identity.sh
dataset=$(resolve_dataset "$r7/config.json" "$r7/launch.json")
test ! -e "$work/attempt"
test ! -e "$work/review.sha256.sig"
test ! -e "$work/review.sha256"
negative=$work/entry-rejections
mkdir "$negative"
reject() {
    local name=$1
    shift
    if "$@" > "$negative/$name.log" 2>&1; then
        echo "unexpected acceptance: $name" >&2
        exit 1
    fi
    test ! -e "$work/attempt"
    grep -q 'R7 gate rejected' "$negative/$name.log"
    echo "rejected $name"
    if [[ $name != *-unsigned ]]; then echo "rejected $name" >> "$work/entry-results.log"; fi
}
restore() {
    if [[ -f $negative/saved ]]; then mv -f "$negative/saved" "$target"; fi
}
trap restore EXIT
for side in cpp rust; do
    input=$r7/config.json
    if [[ $side == rust ]]; then input=$r7/launch.json; fi
    exe=$work/build/capture-$side
    out=$work/attempt/$side
    reject "$side-dataset" "$exe" --preflight "$input" "$r7" "$out"
    cp "$exe" "$negative/$side-copy"
    reject "$side-copy" "$negative/$side-copy" --preflight "$input" "$dataset" "$out"
    for file in cpu.sha256 build/rust.source interface/cpp/cpp-interface.json interface/rust/rust-interface.json \
                interface/input-mapping.json interface/rust/rust-plan.json negative.status event.status regress.status contract.status interface.status contract.log; do
        target=$work/$file
        mv "$target" "$negative/saved"
        case $file in
            cpu.sha256) ;;
            *.status) echo 1 > "$target" ;;
            build/rust.source) cp "$work/build/cpp.source" "$target" ;;
            *.json) jq 'del(.frame_contract_check, .truck, .digest)' "$negative/saved" > "$target" ;;
            *) cp "$negative/saved" "$target"; echo changed >> "$target" ;;
        esac
        reject "$side-$(basename "$file")" "$exe" --preflight "$input" "$dataset" "$out"
        restore
    done
done
shasum -a 256 -c "$work/cpu.sha256" >/dev/null
test "$(grep -c '^rejected ' "$work/entry-results.log")" = 28
echo 0 > "$work/entry.status"
shasum -a 256 "$work/cpu.sha256" "$work/entry.status" "$work/entry-results.log" > "$work/review.sha256"
for side in cpp rust; do
    input=$r7/config.json
    if [[ $side == rust ]]; then input=$r7/launch.json; fi
    reject "$side-unsigned" "$work/build/capture-$side" --review "$input" "$dataset" "$work/attempt/$side"
done
shasum -a 256 -c "$work/review.sha256" >/dev/null
