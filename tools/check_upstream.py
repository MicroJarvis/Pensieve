#!/usr/bin/env python3
"""Audit the engine boundary and the Brush maintenance ledger (Python 3.11+)."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from check_deps import GIT, ROOT, check_graph, family, metadata, read_toml, require

LEDGER = ROOT / "docs/brush-maintenance.toml"
SCOPES = {
    "gpu-device-resource-interop",
    "full-training-state-exact-resume",
    "editing-picking-visibility-aux-outputs",
}


def check_ledger(ledger):
    repo, base, _ = GIT["brush"]
    require(ledger.keys() == {"upstream", "base", "branch", "head", "rollback", "patches"},
            "unexpected or missing ledger fields")
    require(ledger["upstream"] == "https://github.com/" + repo and ledger["base"] == base,
            "ledger differs from pinned Brush baseline")
    require(ledger["rollback"] == base, "rollback must restore the pinned Brush baseline")
    require(isinstance(ledger["branch"], str) and ledger["branch"].strip(), "missing branch")
    require(isinstance(ledger["patches"], list), "expected ordered patches")
    previous = base
    seen = {base}
    for index, patch in enumerate(ledger["patches"], 1):
        require(isinstance(patch, dict), f"patch {index}: expected a table")
        scope = patch.get("scope")
        label = f"patch {index} ({patch.get('commit')})"
        require(isinstance(scope, str) and scope in SCOPES,
                f"{label}: out-of-scope patch {scope!r} under §10, separate decision required")
        status = patch.get("status")
        require(status in ("pending", "submitted", "merged"), f"{label}: invalid upstream status")
        fields = {"scope", "commit", "rollback", "status", "summary"}
        if status == "merged":
            fields.add("upstream_commit")
        require(patch.keys() == fields, f"{label}: expected fields {sorted(fields)}")
        for key in ("commit", "upstream_commit"):
            if key in patch:
                value = patch[key]
                require(isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value)
                        and value != "0" * 40, f"{label}: invalid {key}")
        require(isinstance(patch["summary"], str) and patch["summary"].strip(),
                f"{label}: missing diff summary")
        require(patch["rollback"] == previous, f"{label}: broken rollback chain")
        previous = patch["commit"]
        require(previous not in seen, f"{label}: repeated commit")
        seen.add(previous)
    require(ledger["head"] == previous, "maintenance head differs from patch history")


def check_boundary(data, lock):
    packages = {p["id"]: p for p in data["packages"]}
    nodes = {n["id"]: n for n in data["resolve"]["nodes"]}
    members = {packages[i]["name"]: packages[i] for i in data["workspace_members"]}
    owners = {
        name for name, package in members.items()
        for edge in nodes[package["id"]]["deps"]
        if family(packages[edge["pkg"]]["name"]) == "brush"
    }
    require(owners == {"pensieve-brush"}, f"unexpected direct Brush consumers: {sorted(owners)}")
    engine = members["pensieve-engine"]
    # No route via a facade crate or a renamed dependency, even on another target.
    deps = [dep["name"] for dep in engine["dependencies"]]
    require(not deps and not nodes[engine["id"]]["deps"],
            f"pensieve-engine must be dependency-free, found {deps}")
    # S2 checks every declaration by package name/source (including renamed,
    # optional, target, dev and build deps), pins, and both normal Brush edges.
    check_graph(data, lock)
    adapter = nodes[members["pensieve-brush"]["id"]]
    require(any(edge["pkg"] == engine["id"] and any(k["kind"] is None for k in edge["dep_kinds"])
                for edge in adapter["deps"]), "missing pensieve-brush -> pensieve-engine")
    lib, = [t for t in engine["targets"] if "lib" in t["kind"]]
    return Path(lib["src_path"])


def check_api(source):
    # Have rustc resolve modules, aliases, glob re-exports and macros itself.
    # Deliberately omit --extern and -L. No upstream type may even resolve.
    with tempfile.TemporaryDirectory() as out:
        cmd = ["rustc", "--edition=2024", "--crate-name=pensieve_engine", "--crate-type=lib",
               "--emit=metadata", "--forbid=unsafe_code", "--out-dir", out, str(source)]
        print("+", *cmd, flush=True)
        result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        require(result.returncode == 0,
                f"pensieve-engine API failed standalone compilation (exit {result.returncode}):\n"
                + result.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    ledger = read_toml(args.ledger)
    check_ledger(ledger)
    print(f"OK: §10 ledger {ledger['branch']}, {len(ledger['patches'])} patches")
    source = check_boundary(metadata(), read_toml(ROOT / "Cargo.lock")["package"])
    print("OK: pensieve-brush is the sole direct Brush consumer and depends on pensieve-engine")
    check_api(source)
    print("OK: pensieve-engine compiles without external crates")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"upstream check failed: {error}")
