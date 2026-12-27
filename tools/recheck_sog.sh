#!/usr/bin/env bash
# Reproduce the SOG gates in this checkout. Each invocation has a fresh log root.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d "${SOG_EVIDENCE_ROOT:-${TMPDIR:-/tmp}}/pensieve-sog.XXXXXXXX")
echo "SOG run $out"
git log -1 --format='%H %P' > "$out/commit"
git status --short > "$out/status"
cp docs/sog.md "$out/thresholds.md"
shasum -a 256 crates/pensieve-io/tests/fixtures/sog/*.sog > "$out/fixtures.sha256"

# Check the actual process name and cwd, including full rustup executable paths.
wait_for_pensieve() {
    local pid cwd busy
    while :; do
        busy=
        for pid in $(ps -axo pid=,command= | awk '$2 ~ /(^|\/)(cargo|cargo-clippy|rustc)$/ {print $1}'); do
            cwd=$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' || true)
            case "$cwd" in *Pensieve*|*pensieve*) busy="$busy $pid";; esac
        done
        echo "$(date -u +%FT%TZ) $1 ${busy:-clear}" >> "$out/occupancy"
        [[ -n "$busy" ]] || return 0
        sleep 5
    done
}

run() {
    local tag=$1 rc=0
    shift
    if [[ $1 == cargo || $1 == rustc || $1 == env ]]; then wait_for_pensieve "$tag"; fi
    { printf '%s ' "$tag"; printf '%q ' "$@"; echo; } >> "$out/commands"
    "$@" > "$out/$tag.log" 2>&1 || rc=$?
    echo "$rc" > "$out/$tag.exit"
    echo "$tag exit=$rc"
    if ((rc)); then cat "$out/$tag.log"; exit "$rc"; fi
}

run versions python3 -c 'import sys, PIL; print(sys.version, PIL.__version__)'
run rustc rustc -Vv
run cargo cargo -V
run diff git diff --check origin/main..HEAD
run worktree git diff --check
run fmt cargo fmt --all -- --check
for profile in debug release; do
    dir="$out/$profile"
    mkdir "$dir"
    run "negative-$profile" python3 tools/recheck_sog.py --prepare "$dir"
    set -- cargo test --offline --locked -p pensieve-io -p pensieve-engine
    if [[ $profile == release ]]; then set -- "$@" --release; fi
    run "test-$profile" env PENSIEVE_SOG_RUN="$dir" "$@" -- --nocapture
    run "reader-$profile" python3 tools/recheck_sog.py --verify "$dir"
    if [[ -n ${SOG_PLAYCANVAS_MODULE:-} ]]; then
        run "playcanvas-$profile" node tools/recheck_sog_playcanvas.mjs "$SOG_PLAYCANVAS_MODULE" "$dir"
    fi
done
for version in v2 v3; do
    run "compare-$version" cmp "$out/debug/$version.sog" "$out/release/$version.sog"
done
run workspace cargo test --workspace --offline --locked
run workspace-release cargo test --workspace --offline --locked --release
run clippy cargo clippy --workspace --all-targets --offline --locked -- -D warnings
run residuals find "$out" -name '*.tmp' -print
test ! -s "$out/residuals.log"
git status --short > "$out/status-after"
cmp "$out/status" "$out/status-after"
(
    cd "$out"
    find . -type f ! -name SHA256SUMS -print | LC_ALL=C sort | while IFS= read -r file; do
        shasum -a 256 "$file"
    done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS > /dev/null
    shasum -a 256 SHA256SUMS
)
