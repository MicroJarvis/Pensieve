#!/bin/bash
# Only build the offline replay. No input collection.
set -euo pipefail
out=${1:?build directory}
mkdir -p "$out"
CARGO_TARGET_DIR="$out" cargo build --offline --release --locked -p spirula-io \
    --message-format=json > "$out/ae0102-build.jsonl"
args=()
while read -r name lib; do
    args+=(-L "dependency=$(dirname "$lib")")
    case "$name" in
        spirula_io|serde_json|nalgebra) args+=(--extern "$name=$lib") ;;
    esac
done < <(jq -r 'select(.reason=="compiler-artifact") | .target.name as $n | .filenames[] | select(endswith(".rlib") or endswith(".dylib")) | "\($n) \(.)"' "$out/ae0102-build.jsonl")
rustc --edition 2024 -O "${args[@]}" tools/ae0102/r7.rs -o "$out/ae0102-replay"
