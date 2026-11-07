#!/usr/bin/env bash
# Offline historical Rust writers; no hand-authored plan digest or moments.
set -euo pipefail
compat_tool="$(cd "$(dirname "$0")" && pwd)"
compat_repo="$(git -C "$compat_tool" rev-parse --show-toplevel)"
compat_output="${1:?pass a fresh output directory}"
mkdir "$compat_output"
compat_output="$(cd "$compat_output" && pwd)"
compat_tmp="$(mktemp -d "${TMPDIR:-/tmp}/spirula-plan-compat.XXXXXX")"
trap 'rm -rf "$compat_tmp"' EXIT
# Optional: pass a family name as $2 to regenerate only that family.
compat_only="${2:-}"
for compat_case in \
  legacy-v1:cdfeb64a9864b0ebed866279a1f49ed15fbd7435 \
  strategy-initial-v1:51b1798ce00f0f8a1fc31ec6706f6ce60ec4b31c \
  strategy-v1:4297462ea49384befe83d2bf1d315139bc185617 \
  strategy-v2:8244a0cac7b1ae0cbbb2950b836f3216ad4ded57 \
  step-v3:0cfb1016e2c2eafac85b4b55ba1f45df87c00adf \
  configured-v4:bf929b1ef51a28e0213dec6ef4548096886e0753 \
  gpu-loss-v5:aa87329662daed6ee1476c7e7cf6d52d84f7106b; do
  compat_family="${compat_case%%:*}"
  if [ -n "$compat_only" ] && [ "$compat_family" != "$compat_only" ]; then
    continue
  fi
  compat_revision="${compat_case#*:}"
  compat_source="$compat_tmp/$compat_family/source"
  compat_driver="$compat_tmp/$compat_family/driver"
  mkdir -p "$compat_source" "$compat_driver/src"
  git -C "$compat_repo" archive "$compat_revision" | tar -x -C "$compat_source"
  cp "$compat_tool/main.rs" "$compat_driver/src/main.rs"
  cat > "$compat_driver/Cargo.toml" <<EOF
[package]
name = "spirula-plan-compat-writer"
version = "0.0.0"
edition = "2024"
[dependencies]
serde_json = "1.0.154"
spirula-core = { path = "$compat_source/crates/spirula-core" }
spirula-io = { path = "$compat_source/crates/spirula-io" }
spirula-render = { path = "$compat_source/crates/spirula-render" }
spirula-train = { path = "$compat_source/crates/spirula-train" }
EOF
  cargo run --offline --manifest-path "$compat_driver/Cargo.toml" -- \
    "$compat_output/$compat_family"
  # The writer has exited. Its empty advisory-lock sidecars are not fixtures.
  rm "$compat_output/$compat_family/default.checkpoint.json.spirula-lock" \
     "$compat_output/$compat_family/separate-horizons.checkpoint.json.spirula-lock"
  if [ "$compat_family" = step-v3 ]; then
    cp "$compat_tool/step-v3-exact.rs" "$compat_driver/src/main.rs"
    cargo run --offline --manifest-path "$compat_driver/Cargo.toml" -- \
      "$compat_output/$compat_family"
  fi
done
