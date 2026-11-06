#!/usr/bin/env bash
# Compile only the archived pin; never change or link the reference runtime.
set -euo pipefail
strategy_dir="$(cd "$(dirname "$0")" && pwd)"
strategy_ref="${SPIRULA_REFERENCE_REPO:?set SPIRULA_REFERENCE_REPO}"
strategy_pin=9a24f09927944a795e7ba1bd8243a625bf419479
bash "$strategy_dir/../reference-baseline.sh" check >&2
strategy_tmp="$(mktemp -d "${TMPDIR:-/tmp}/spirula-strategy-golden.XXXXXX")"
trap 'rm -rf "$strategy_tmp"' EXIT
git -C "$strategy_ref" archive "$strategy_pin" -- \
  src/config/TrainConfig.h src/config/TrainConfigJson.h \
  src/data/Json.h src/data/JsonField.h src/data/JsonWrite.h | tar -x -C "$strategy_tmp"
"${CXX:-c++}" -std=c++17 -O2 -I"$strategy_tmp/src" \
  "$strategy_dir/main.cpp" -o "$strategy_tmp/oracle"
"$strategy_tmp/oracle" "$@"
