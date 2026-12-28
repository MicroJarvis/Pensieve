#!/usr/bin/env bash
# The archived copy is pinned by the adjacent REVISION file.
set -euo pipefail
root=$(cd "${1:?usage: $0 CLEAN_WORKTREE [OUTPUT_PARENT]}" && pwd -P)
parent=$(cd "${2:-${TMPDIR:-/tmp}}" && pwd -P)
script_dir=$(cd "$(dirname "$0")" && pwd -P)
base=7f93042e8e39e3aa1ee8d22431701c470e4d944d
cd "$root"
[[ $(git rev-parse --show-toplevel) == "$root" ]] || { echo 'Expected a worktree root' >&2; exit 2; }
sha=$(git rev-parse HEAD)
if [[ -f "$script_dir/REVISION" && $(cat "$script_dir/REVISION") != "$sha" ]]; then
    echo 'HEAD differs from archived REVISION' >&2
    exit 2
fi
check_tree() {
    local changes
    changes=$(git status --porcelain --untracked-files=all)
    [[ -z $changes && $(git rev-parse HEAD) == "$sha" ]] || { echo 'Dirty or changed worktree' >&2; exit 2; }
}
check_tree
[[ $(uname -s) == Darwin ]] || { echo 'Requires macOS Metal' >&2; exit 2; }
[[ "$parent/" != "$root/"* ]] || { echo 'Output must be outside the worktree' >&2; exit 2; }
out=$(mktemp -d "$parent/picking-140.XXXXXXXX")
echo "$out"
printf '%s\n' "$sha" > "$out/REVISION"
cp "$script_dir/reverify_picking_modes.sh" "$out/"
export CARGO_NET_OFFLINE=true
run() {
    local name=$1 rc=0
    shift
    printf '%s\n' "$name"
    "$@" > "$out/$name.log" 2>&1 || rc=$?
    {
        printf '%s.log\t%s\t' "$name" "$rc"
        printf '%q ' "$@"
        printf '\n'
    } >> "$out/commands.tsv"
    if (( rc != 0 )); then
        tail -n 30 "$out/$name.log" >&2
        exit "$rc"
    fi
}
run revision git show -s --format='%H %P %s' HEAD
run system sw_vers
run rustc rustc -Vv
run cargo cargo -V
run diff-check git diff --check
# Archived runs can also be replayed in a clean tree without remote refs.
main=$(git rev-parse --verify -q origin/main || true)
if [[ -f "$script_dir/main.log" ]]; then
    base=$(cat "$script_dir/main.log")
elif [[ -n "$main" ]]; then
    base=$main
fi
if [[ "$main" == "$base" ]]; then
    base=origin/main
fi
run main git rev-parse "$base"
run diff-main git diff --check "$base..HEAD"
run fmt cargo fmt --all -- --check
run clippy cargo clippy --workspace --all-targets --offline --locked -- -D warnings
run test-debug cargo test --workspace --offline --locked
run test-release cargo test --workspace --offline --locked --release
run metal-debug cargo test -p pensieve-application --test picking --offline --locked -- --nocapture
run metal-release cargo test -p pensieve-application --test picking --offline --locked --release -- --nocapture
for profile in debug release; do
    grep -q 'backend: Metal' "$out/metal-$profile.log"
    grep -q 'deep projected=64 retained=64' "$out/metal-$profile.log"
    grep -q 'rounded-depth rounded-instance' "$out/metal-$profile.log"
    grep -q 'rounded-depth rounded-stable' "$out/metal-$profile.log"
    grep -q 'test headless_metal_matches_cpu_per_pixel ... ok' "$out/metal-$profile.log"
done
check_tree
cd "$out"
shasum -a 256 REVISION reverify_picking_modes.sh commands.tsv *.log > SHA256SUMS
shasum -a 256 -c SHA256SUMS
shasum -a 256 SHA256SUMS
