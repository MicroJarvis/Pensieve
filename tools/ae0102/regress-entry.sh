#!/bin/bash
# Private unsigned CPU review only. Always restore the candidate receipt before
# proceeding to the next mutation. Neither probe may create an attempt.
set -euo pipefail
cd "$(dirname "$0")/../.."
set -C
work=$1
test "$(realpath "$work")" = "$work"
case "$work/" in "$PWD/"*) exit 2 ;; esac
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
source tools/ae0102/probe-identity.sh
dataset=$(resolve_dataset "$r7/config.json" "$r7/launch.json")
for output in attempt review.sha256 entry.status entry-results.log; do
    test ! -e "$work/$output"
    test ! -L "$work/$output"
done
negative=$work/entry-rejections
mkdir "$negative"
# Absence of a valid CPU receipt must not turn the entire negative matrix green.
# Exercise the real executables from unrelated directories, stopping before GPU.
cwd=$negative/cwd
mkdir "$cwd"
for name in cpu.sha256 entry.status resource.status review.sha256; do
    echo unrelated > "$cwd/$name"
done
shasum -a 256 "$cwd"/* > "$negative/cwd.sha256"
admit_cpu() {
    local side=$1 mode=$2 from=$3 input=$r7/config.json
    if [[ $side == rust ]]; then input=$r7/launch.json; fi
    (cd "$from" && env -i HOME=/Users/tfjiang PATH=/usr/bin:/bin LC_ALL=C \
        "$work/build/capture-$side" "$mode" "$input" "$dataset" "$work/attempt/$side")
    test ! -e "$work/attempt"
    echo "accepted $side $mode from $from"
}
for side in cpp rust; do admit_cpu "$side" --preflight "$cwd"; done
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
    case $name in
        receipt-*) echo "rejected $name" >> "$negative/receipt-results.log" ;;
        *) echo "rejected $name" >> "$work/entry-results.log" ;;
    esac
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
    # A valid checksum of a different path must fail just like damaged bytes.
    target=$work/cpu.sha256
    for fault in wrong-work changed symlink; do
        mv "$target" "$negative/saved"
        case $fault in
            wrong-work) cp "$negative/cwd.sha256" "$target" ;;
            changed) { cat "$negative/saved"; echo altered; } > "$target" ;;
            symlink) ln -s "$negative/saved" "$target" ;;
        esac
        reject "receipt-$side-$fault" "$exe" --preflight "$input" "$dataset" "$out"
        restore
    done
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
# Issue #84 policy revision removes the unsigned review rejection. Keep the
# receipt self-check for auditability while retaining all other entry tests.
shasum -a 256 -c "$work/review.sha256" >/dev/null
test "$(grep -c '^rejected ' "$negative/receipt-results.log")" = 6
for side in cpp rust; do admit_cpu "$side" --review /; done
shasum -a 256 -c "$negative/cwd.sha256" >/dev/null
