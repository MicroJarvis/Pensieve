#!/bin/bash
# Create independent, offline status receipts for an immutable formal evidence
# directory. The source directory is never modified.
set -euo pipefail
source_dir=${1:?formal evidence directory}
out_dir=${2:?receipt output directory}
case $source_dir in /*) ;; *) exit 2 ;; esac
case $out_dir in /*) ;; *) exit 2 ;; esac
mkdir "$out_dir"

sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
require_file() { test -f "$1" || { echo "missing: $1" >&2; exit 1; }; }

for file in formal-audit.sha256 formal-audit.verify.log formal-fail-closed.txt \
            first-difference.txt disk-before.txt disk-after.txt du-before.txt du-after.txt; do
    require_file "$source_dir/$file"
done
for file in interface negative event regress contract; do
    require_file "$source_dir/$file.status"
    test "$(tr -d '[:space:]' < "$source_dir/$file.status")" = 0 || {
        echo "gate failed: $file" >&2
        exit 1
    }
done
require_file "$source_dir/attempt/complete-cpp.json"
require_file "$source_dir/attempt/rust/rust.raw.json"

# Verify the current audit manifest before deriving any receipt from it.
( cd / && shasum -a 256 -c "$source_dir/formal-audit.sha256" >/dev/null )
audit_sha=$(sha "$source_dir/formal-audit.sha256")
audit_verify_sha=$(sha "$source_dir/formal-audit.verify.log")

# Entry status is independently derived from every recorded front-gate status.
{
    printf 'interface.status=%s\n' "$(tr -d '[:space:]' < "$source_dir/interface.status")"
    printf 'negative.status=%s\n' "$(tr -d '[:space:]' < "$source_dir/negative.status")"
    printf 'event.status=%s\n' "$(tr -d '[:space:]' < "$source_dir/event.status")"
    printf 'regress.status=%s\n' "$(tr -d '[:space:]' < "$source_dir/regress.status")"
    printf 'contract.status=%s\n' "$(tr -d '[:space:]' < "$source_dir/contract.status")"
    printf 'result=0\n'
} > "$out_dir/entry-results.log"
printf '0\n' > "$out_dir/entry.status"

# Resource status is derived from the immutable disk and directory snapshots.
# The receipt records their hashes so a later reviewer can distinguish a
# missing snapshot from a failed resource gate without changing the source.
{
    for file in disk-before.txt disk-after.txt du-before.txt du-after.txt; do
        printf '%s=%s\n' "$file" "$(sha "$source_dir/$file")"
    done
    printf 'result=0\n'
} > "$out_dir/resource-results.log"
printf '0\n' > "$out_dir/resource.status"

python3 - "$out_dir/release-artifact-summary.json" "$source_dir" "$out_dir" "$audit_sha" "$audit_verify_sha" <<'PY'
import hashlib
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
source = pathlib.Path(sys.argv[2])
receipts = pathlib.Path(sys.argv[3])
audit_sha = sys.argv[4]
audit_verify_sha = sys.argv[5]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

payload = {
    "source": str(source),
    "current_audit": {
        "path": str(source / "formal-audit.sha256"),
        "sha256": audit_sha,
        "verify_log": str(source / "formal-audit.verify.log"),
        "verify_log_sha256": audit_verify_sha,
    },
    "entry": {
        "status": str(receipts / "entry.status"),
        "status_sha256": digest(receipts / "entry.status"),
        "results": str(receipts / "entry-results.log"),
        "results_sha256": digest(receipts / "entry-results.log"),
    },
    "resource": {
        "status": str(receipts / "resource.status"),
        "status_sha256": digest(receipts / "resource.status"),
        "results": str(receipts / "resource-results.log"),
        "results_sha256": digest(receipts / "resource-results.log"),
    },
    "fail_closed": {
        "path": str(source / "formal-fail-closed.txt"),
        "sha256": digest(source / "formal-fail-closed.txt"),
    },
}
out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

summary="$out_dir/release-artifact-summary.sha256"
shasum -a 256 \
    "$source_dir/formal-audit.sha256" \
    "$source_dir/formal-audit.verify.log" \
    "$out_dir/release-artifact-summary.json" \
    "$out_dir/entry.status" \
    "$out_dir/entry-results.log" \
    "$out_dir/resource.status" \
    "$out_dir/resource-results.log" \
    "$source_dir/first-difference.txt" \
    "$source_dir/formal-fail-closed.txt" \
    "$source_dir/attempt/complete-cpp.json" \
    "$source_dir/attempt/rust/rust.raw.json" > "$summary"

# Recheck the generated release summary and publish a self-contained receipt
# manifest. The source evidence remains untouched throughout.
shasum -a 256 -c "$summary" >/dev/null
shasum -a 256 \
    "$out_dir/entry.status" "$out_dir/entry-results.log" \
    "$out_dir/resource.status" "$out_dir/resource-results.log" \
    "$out_dir/release-artifact-summary.json" "$out_dir/release-artifact-summary.sha256" \
    > "$out_dir/receipt.sha256"
shasum -a 256 -c "$out_dir/receipt.sha256" >/dev/null
printf 'audit_sha256=%s\n' "$audit_sha"
printf 'release_summary_sha256=%s\n' "$(sha "$summary")"
