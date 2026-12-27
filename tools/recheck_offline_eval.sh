#!/bin/bash
# Run from an independent checkout with the locked dependencies cached.
# Each command keeps its own output and original exit code, even on failure.
set -eu
cd "$(git rev-parse --show-toplevel)"
parent=${1:-target}
mkdir -p "$parent"
out=$(mktemp -d "$parent/offline-eval.XXXXXXXX")
echo "Evidence $out"
failed=0
record() {
    name=$1
    shift
    dir="$out/$name"
    mkdir "$dir"
    printf '%q ' "$@" > "$dir/command"
    printf '\n' >> "$dir/command"
    rc=0
    "$@" > "$dir/output" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$dir/exit"
    echo "$name $rc"
    if [ "$rc" -ne 0 ]; then
        tail -20 "$dir/output"
        if [ "$failed" -eq 0 ]; then failed=$rc; fi
    fi
}

record head git rev-parse HEAD
record status git status --short --branch
record diff git diff --check
record fmt cargo fmt --all -- --check
record debug-unit cargo test --offline --locked -p pensieve-application --lib offline_eval:: -- --nocapture --test-threads=1
record release-unit cargo test --offline --locked --release -p pensieve-application --lib offline_eval:: -- --nocapture --test-threads=1
record debug-metal cargo test --offline --locked -p pensieve-application --test offline_eval_metal -- --nocapture
record release-metal cargo test --offline --locked --release -p pensieve-application --test offline_eval_metal -- --nocapture
# An empty platform-gated test target must never count as a Metal pass.
for mode in debug release; do
    record "$mode-coverage" grep -F 'test shared_metal_session_rejects_stale_declaration_and_preserves_state ... ok' "$out/$mode-metal/output"
    for field in session data asset; do
        record "$mode-$field" grep -F "transfer=$field rejected=SnapshotChanged same_source=ok identical_archive=false" "$out/$mode-metal/output"
    done
    record "$mode-engine" grep -F 'EngineWorker direct published=Some(ModelRevision(3)) render=ok' "$out/$mode-metal/output"
done
record debug-workspace cargo test --offline --locked --workspace --all-targets
record release-workspace cargo test --offline --locked --workspace --all-targets --release
record clippy cargo clippy --offline --locked --workspace --all-targets -- -D warnings
record final-status git status --short --branch
exit "$failed"
