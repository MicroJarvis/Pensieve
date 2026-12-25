"""Rebuild, isolate, capture and replay #100 on the local Apple Silicon host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_deps import require
from zero_copy_trace import commands

PYTHON = [sys.executable, "-B"]
TARGET = "aarch64-apple-darwin"


def run(out, name, args, case=None):
    line = (f"PENSIEVE_CASE={case} " if case else "") + shlex.join(map(str, args))
    print(line, flush=True)
    with (out / "commands.txt").open("a") as script:
        print(line, file=script)
    env = os.environ.copy()
    if case:
        env["PENSIEVE_CASE"] = case
    with (out / (name + ".log")).open("wb") as log:
        result = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"exit {result.returncode}, see {log.name}")


def gate(out, training, regression, *, training_sample="synthetic-97"):
    mode = "internal-training" if training else "internal"
    options = ["--purpose", mode, "--sample", training_sample if training else "mock-11"]
    graph = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--offline", "--locked", "--format-version", "1"], cwd=ROOT))
    manifest, = [p["manifest_path"] for p in graph["packages"] if p["name"] == "brush-serde"]
    brush = ["--brush", Path(manifest).parents[2]]
    if regression:
        for tool in ("deps", "upstream", "pose_tools", "vgg_provenance", "attribution"):
            extra = {"deps": [*brush, "--output", out / "deps"], "vgg_provenance": brush}.get(tool, [])
            run(out, tool, [*PYTHON, f"tools/check_{tool}.py", *extra])
        for tool in ("deps", "upstream", "pose_tools", "vgg_provenance", "attribution", "admission", "isolation"):
            extra = brush if tool in ("isolation", "vgg_provenance") else []
            run(out, "test_" + tool, [*PYTHON, f"tools/test_check_{tool}.py", *extra])
    run(out, "admission", [*PYTHON, "tools/check_admission.py", *options])
    run(out, "isolation", [*PYTHON, "tools/check_isolation.py", *brush, *options,
                           *(["--contains-weights"] if training else [])])
    if regression:
        flags = ["--workspace", "--locked", "--offline", "--target", TARGET]
        if training:
            flags.extend(["--target-dir", "target/internal-training", "--features", "pensieve-brush/internal-training"])
        for op in ("check", "test", "clippy", "doc"):
            args = ["test", "--doc"] if op == "doc" else [op, "--all-targets"]
            run(out, "cargo-" + op, ["cargo", *args, *flags, *(["--", "-D", "warnings"] if op == "clippy" else [])])

    manifest = ROOT / "target" / ("admission-training" if training else "admission") / "cargo-test.jsonl"
    with manifest.open() as src:
        probe, = [Path(m["executable"]).resolve(strict=True) for m in map(json.loads, src)
                  if m.get("target", {}).get("name") == "pensieve_brush" and m.get("executable")]
    base = ROOT / "target"
    if training:
        base /= "internal-training"
    require(probe.is_relative_to(base / TARGET / "debug"), "unexpected probe location")
    with probe.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    (out / "probe.sha256").write_text(f"{digest}  {probe}\n")
    if training:
        require(f"sha256={digest}" in (out / "isolation.log").read_text(), "unverified training binary")
    return probe


def capture(regression):
    out = Path(tempfile.mkdtemp(prefix="zero-copy-", dir=ROOT / "target"))
    print(out, flush=True)
    (out / "replay.sh").write_text('set -e\ncd "$(dirname "$0")/../.."\n'
                                   + shlex.join(["python3", "-B", "benchmarks/zero_copy.py", *sys.argv[1:]]) + "\n")
    script = out / "trace.lldb"
    script.write_text("\n".join(commands()) + "\n")
    for name, args in (("head", ["git", "rev-parse", "HEAD"]), ("status", ["git", "status", "--short"]),
                       ("rust", ["rustc", "-vV"]), ("lldb", ["lldb", "--version"]), ("os", ["sw_vers"])):
        if args[0] != "git" or (ROOT / ".git").exists():
            run(out, name, args)
    for training in (False, True):
        directory = out / ("training" if training else "default")
        directory.mkdir()
        probe = gate(directory, training, regression)
        cases = ("direct", "reupload") if training else ("texture", "buffer", "cpu", "write", "device")
        test = "training::probe::evidence::resident" if training else "display::controls::relay_frame"

        def trace(case):
            run(out, case, ["lldb", "-b", "-x", "-s", script, "--", probe, "--exact", test,
                            "--ignored", "--nocapture"], case)
        # Independent processes and files. These are correctness runs, never timings.
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(trace, cases))
        if not training and regression:
            run(out, "ownership", ["env", "PENSIEVE_BUFFER_CHILD=1", probe, "--exact",
                                   "display::buffered::ownership_on_metal", "--nocapture"])
    if regression:
        run(out, "fmt", ["cargo", "fmt", "--all", "--", "--check"])
        if (ROOT / ".git").exists():
            run(out, "diff", ["git", "diff", "--check"])
    run(out, "suite", [*PYTHON, "tests/rendering/test_zero_copy.py", out])
    with (out / "SHA256SUMS").open("w") as sums:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                with path.open("rb") as src:
                    print(hashlib.file_digest(src, "sha256").hexdigest(), " " + str(path.relative_to(out)), file=sums)
    print((out / "suite.log").read_text())
    print(out)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", choices=["internal-training"], required=True)
    parser.add_argument("--regression", action="store_true", help="also run all workspace and policy controls")
    args = parser.parse_args()
    (ROOT / "target").mkdir(exist_ok=True)
    capture(args.regression)
