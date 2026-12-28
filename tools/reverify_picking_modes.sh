#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:?usage: $0 CLEAN_WORKTREE [EVIDENCE_DIR]}
EVIDENCE=${2:-"$(cd "$(dirname "$ROOT")" && pwd)/p3-e1-s3-picking-modes-evidence"}
ROOT=$(cd "$ROOT" && pwd)
mkdir -p "$EVIDENCE"

if [[ -n $(git -C "$ROOT" status --porcelain) ]]; then
  echo "worktree is not clean: $ROOT" >&2
  exit 2
fi

run() {
  local name=$1
  shift
  printf '\n== %s ==\n' "$name" | tee "$EVIDENCE/$name.log"
  printf '$'
  printf ' %q' "$@"
  printf '\n' | tee -a "$EVIDENCE/$name.log"
  (cd "$ROOT" && "$@") 2>&1 | tee -a "$EVIDENCE/$name.log"
}

run diff-check git diff --check 7f93042e..HEAD
run fmt cargo fmt --all -- --check
run clippy cargo clippy --workspace --all-targets -- -D warnings
run test-debug cargo test --workspace
run test-release cargo test --workspace --release
if [[ "$(uname -s)" == Darwin ]]; then
  run metal-debug cargo test -p pensieve-application --test picking -- --nocapture
  run metal-release cargo test -p pensieve-application --test picking --release -- --nocapture
fi

(
  cd "$ROOT"
  git rev-parse HEAD
  git rev-list --left-right --count origin/main...HEAD
) | tee "$EVIDENCE/revision.log"

find "$EVIDENCE" -type d -name target -prune -exec sh -c 'echo "evidence contains target: $1" >&2; exit 1' _ {} \;
(
  cd "$EVIDENCE"
  find . -type f ! -name SHA256SUMS ! -name SHA256SUMS.self -print | LC_ALL=C sort | while IFS= read -r file; do
    shasum -a 256 "$file"
  done
) > "$EVIDENCE/SHA256SUMS"
shasum -a 256 "$EVIDENCE/SHA256SUMS" | tee "$EVIDENCE/SHA256SUMS.self"
