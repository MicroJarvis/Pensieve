#!/usr/bin/env python3
"""Offline #111 and #112 replay on the reviewed host. Run in a source copy without Git or prior logs."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from check_admission import TARGET, TRAIN_FEATURE
from check_deps import ROOT

GATES = ("deps", "upstream", "admission", "attribution", "vgg_provenance", "isolation", "pose_tools")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also run all gates, controls and workspace checks")
    parser.add_argument("--internal-training", action="store_true",
                        help="173 local synthetic checks only, contains weights, no distribution")
    args = parser.parse_args()
    training = args.internal_training
    profile = "internal-training" if training else "default"
    logs = ROOT / "target" / "ply" / profile
    logs.mkdir(parents=True, exist_ok=True)
    print(f"{profile} logs in {logs}", flush=True)

    def run(name, *cmd, window=False):
        command = shlex.join(map(str, cmd))
        print("+", command, flush=True)
        path = logs / (name + ".log")
        with path.open("w") as log:
            print("+", command, file=log, flush=True)
            env = os.environ.copy()
            env.pop("PENSIEVE_METAL", None)
            if window:
                env["PENSIEVE_METAL"] = "load"
                print("PENSIEVE_METAL=load", file=log, flush=True)
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env=env, timeout=120 if window else None)
            print(f"exit={result.returncode}", file=log)
        if result.returncode:
            sys.exit(f"{name} failed, see {path}")

    # Locate the exact Cargo checkout, including the Git objects used by the gates.
    graph = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--offline", "--locked", "--format-version", "1"], cwd=ROOT))
    manifest, = [p["manifest_path"] for p in graph["packages"] if p["name"] == "brush-serde"]
    brush = ["--brush", Path(manifest).parents[2]]
    purpose = (["--purpose", "internal-training", "--sample", "synthetic-97"] if training
               else ["--purpose", "internal", "--sample", "mock-11"])
    options = {
        "deps": [*brush, "--output", logs / "deps"],
        "admission": purpose,
        "vgg_provenance": brush,
        "isolation": [*brush, *purpose] + (["--contains-weights"] if training else []),
    }
    for gate in GATES if args.full else ("admission", "isolation"):
        run(gate, sys.executable, "-B", f"tools/check_{gate}.py", *options.get(gate, []))
        if args.full:
            extra = brush if gate in ("vgg_provenance", "isolation") else []
            run("test_" + gate, sys.executable, "-B", f"tools/test_check_{gate}.py", *extra)

    flags = ["--workspace", "--locked", "--offline", "--target", TARGET]
    if training:
        flags.extend(["--features", TRAIN_FEATURE, "--target-dir", "target/internal-training"])
    else:
        flags.extend(["--target-dir", "target"])
    run("ply", "cargo", "test", *flags, "--lib", "--", "ply::tests", "reimport", "--nocapture", "--test-threads=1")
    evidence = (logs / "ply.log").read_text()
    for fmt in ("ascii", "binary_little_endian"):
        for k in (1, 4, 9, 16, 25):
            if not any(fmt + " n=" in line and f" k={k} raw Brush" in line
                       for line in evidence.splitlines()):
                sys.exit(f"missing reference comparison for {fmt} K={k}")
    if "minimal_columns_crlf_and_final_ascii_token_without_lf ... ok" not in evidence:
        sys.exit("missing ASCII last token check")
    run("loading", "cargo", "test", *flags, "--lib", "--", "loading::tests", "shared_parameters_on_metal",
        "--nocapture", "--test-threads=1")
    evidence = (logs / "loading.log").read_text()
    for marker in ("PASS publication, cancellation", "PASS Metal two-batch readback",
                   "CPU budget exceeded", "GPU budget exceeded", "backpressure fail=true"):
        if marker not in evidence:
            sys.exit(f"missing loader evidence: {marker}")
    run("window", "cargo", "test", *flags, "--test", "metal", window=True)
    if "PASS Studio slow read" not in (logs / "window.log").read_text():
        sys.exit("missing native window evidence")
    if args.full:
        run("check", "cargo", "check", *flags, "--all-targets")
        run("test", "cargo", "test", *flags, "--all-targets")
        run("clippy", "cargo", "clippy", *flags, "--all-targets", "--", "-D", "warnings")
        run("doc", "cargo", "test", *flags, "--doc")
        run("fmt", "cargo", "fmt", "--all", "--check")
    print(f"OK: {profile} #111/#112 replay")


if __name__ == "__main__":
    main()
