#!/bin/bash
# Use a fresh, caller-owned directory. Only the copies below are mutated.
set -euo pipefail
src=$1
work=$2
build=$3
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir "$work"
cp -R "$src" "$work/relocated"
export AE0102_ORIGINALS="$work/relocated" SPIRULA_FIXTURES="$work" AE0102_DIAGNOSTIC_ONLY=1
replay="$build/ae0102-replay"
bundle="$work/ae0102"
state="$bundle/state-summary.json"
index="$bundle/recomputation-evidence.json"
consumer=$(cargo test --locked --offline --release -p spirula-io --test ae0102_reference --no-run --message-format=json | jq -r 'select(.target.name=="ae0102_reference" and .executable) | .executable')
test -x "$consumer"
bash "$repo/tools/ae0102/replay.sh" "$build"
"$replay" diagnostic "$AE0102_ORIGINALS" "$bundle"
compare_bundle() {
    local expected=$1
    local actual=$2
    test "$(find "$expected" -maxdepth 1 -type f | wc -l | tr -d ' ')" = \
        "$(find "$actual" -maxdepth 1 -type f | wc -l | tr -d ' ')"
    for expected_file in "$expected"/*; do
        local name=${expected_file##*/}
        case "$name" in
            identity.json|recomputation-evidence.json) continue ;;
        esac
        cmp "$expected_file" "$actual/$name"
    done
    jq -S . "$expected/identity.json" > "$work/expected-identity.json"
    jq -S . "$actual/identity.json" > "$work/actual-identity.json"
    cmp "$work/expected-identity.json" "$work/actual-identity.json"
    jq -S '.artifacts_sha256["identity.json"] = "<identity-bytes-order-dependent>"' \
        "$expected/recomputation-evidence.json" > "$work/expected-recomputation.json"
    jq -S '.artifacts_sha256["identity.json"] = "<identity-bytes-order-dependent>"' \
        "$actual/recomputation-evidence.json" > "$work/actual-recomputation.json"
    cmp "$work/expected-recomputation.json" "$work/actual-recomputation.json"
}
compare_bundle fixtures/ae0102 "$bundle"
"$consumer"
reject() {
    local name=$1
    shift
    if "$@" > "$work/$name.log" 2>&1; then echo "unexpected acceptance: $name"; exit 1; fi
    grep -q 'panicked at' "$work/$name.log"
}
reject strict_publish "$replay" strict "$AE0102_ORIGINALS" "$work/new"
AE0102_DIAGNOSTIC_ONLY=0 reject strict_consume "$consumer"
test ! -e "$work/new"
reindex() {
    (cd "$bundle" && shasum -a 256 *.json *.ply) | awk '$2!="recomputation-evidence.json" {print $2,$1}' | \
        jq -Rn '[inputs | split(" ") | {key:.[0],value:.[1]}] | from_entries | select(length==14)' > "$work/hashes"
    jq --slurpfile hashes "$work/hashes" '.artifacts_sha256=$hashes[0]' "$index" > "$work/index"
    mv "$work/index" "$index"
}
refuse_both() {
    reject "$1-publish" "$replay" diagnostic "$AE0102_ORIGINALS" "$work/new" "$bundle"
    test ! -e "$work/new"
    reject "$1-consume" "$consumer"
    echo "dual rejection $1"
}
while read -r name expression; do
    case "$name" in
        checks) jq "$expression" fixtures/ae0102/recomputation-evidence.json > "$index" ;;
        generation) cp "$AE0102_ORIGINALS/base/state-summary.json" "$state" ;;
        *) jq "$expression" fixtures/ae0102/state-summary.json > "$state" ;;
    esac
    reindex
    refuse_both "$name"
    cp fixtures/ae0102/{state-summary,recomputation-evidence}.json "$bundle/"
done <<'MUTATIONS'
model del(.initial_model)
projection del(.camera_projection)
event del(.step_1.event_sha256)
forged .step_1.event_sha256=("0"*64)
default del(.default_path)
current_model del(.default_path.initial_model)
current_projection del(.default_path.camera_projection)
wrong_projection .default_path.camera_projection[0].rust_uvz[0]+=1
wrong_visibility .default_path.camera_projection[0].rust_visible=false
frame .default_path.same_frame=false
wrong_frame .default_path.sampler.cpp_delivered.image_id=150
wrong_version .default_path.producers.rust.source_head=("a"*40)
wrong_order .default_path.producers.cpp.order_head|=reverse
wrong_step .step_1.step_index=2
seed del(.default_path.producers.cpp.resolved_seed)
side del(.default_path.observations.cpp)
empty .default_path.camera_projection=[]
missing .paired_step.missing=[]
forged_pass .paired_step.status="pass"
checks .checks=[]
generation prior
MUTATIONS
for file in r6a/rust/rust.rgb r6b/cpp/cpp-sampler.json r7/cpp-production r7/rust.bin r7/launch.json t07/train.stdout; do
    mv "$AE0102_ORIGINALS/$file" "$work/saved"
    refuse_both "missing-$(basename "$file")"
    mv "$work/saved" "$AE0102_ORIGINALS/$file"
done
cp "$src/r7/rust.bin" "$work/untouched"
perl -e 'open my $f,"+<",shift or die; seek $f,8,0; read $f,my $x,1; seek $f,8,0; print $f chr(ord($x)^1)' "$AE0102_ORIGINALS/r7/rust.bin"
refuse_both changed_byte
reject retry "$replay" diagnostic "$AE0102_ORIGINALS" "$bundle"
compare_bundle fixtures/ae0102 "$bundle"
mv "$work/untouched" "$AE0102_ORIGINALS/r7/rust.bin"
"$replay" diagnostic "$AE0102_ORIGINALS" "$work/new"
compare_bundle "$bundle" "$work/new"
"$consumer"
test -z "$(find "$work" -name '.ae0102-*' -print -quit)"
echo 'relocation, isolated failure and retry passed'
