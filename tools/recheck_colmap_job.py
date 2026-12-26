#!/usr/bin/env python3
"""#123 fresh captures. Default checks denial only. --live requires both grants."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check_deps import ROOT, require
from colmap_views import NAMES, generate
from recheck_colmap import strict_object

TARGET = "aarch64-apple-darwin"
PINS = ROOT / "crates/pensieve-reconstruction/src/colmap/views.sha256"


def build(out):
    log = subprocess.check_output(["cargo", "build", "--workspace", "--lib", "--locked", "--offline",
                                   "--target", TARGET, "--message-format=json"], cwd=ROOT)
    (out / "build.jsonl").write_bytes(log)
    return link(out, log)


def link(out, log):
    rows = list(map(json.loads, log.splitlines()))
    probe = out / "job"
    debug = ROOT / "target" / TARGET / "debug"
    args = ["rustc", "--edition=2024", "-Dwarnings", "--target", TARGET, "tools/colmap_job.rs",
            "-o", probe]
    for directory in sorted({Path(f).parent for row in rows for f in row.get("filenames", [])}):
        require(directory.resolve(strict=True).is_relative_to(ROOT / "target"), "unexpected build path")
        args.extend(["-L", f"dependency={directory}"])
    for name in ("pensieve_application", "pensieve_reconstruction", "pensieve_core"):
        lib, = [Path(f) for row in rows if row.get("target", {}).get("name") == name
                for f in row["filenames"] if f.endswith(".rlib")]
        require(lib.resolve(strict=True).is_relative_to(debug), "unexpected library")
        args.extend(["--extern", f"{name}={lib}"])
    subprocess.run(args, cwd=ROOT, check=True)
    return probe


def capture(probe, root, mode):
    run = subprocess.run([probe, mode, root], env={"PATH": str(root / "no-tools")},
                         cwd=root, capture_output=True, timeout=320)
    return [run.returncode, run.stdout.decode(), run.stderr.decode()]


def verify_views(root, pins):
    images = root / "images"
    require(not images.is_symlink() and sorted(p.name for p in images.iterdir()) == list(NAMES),
            "wrong input list")
    for name in NAMES:
        path = images / name
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == pins[name],
                f"wrong image: {name}")


def expected(root):
    rows = [["fixed", 0, "fixed views verified\n", ""]]
    for case in ("changed", "missing", "extra", "symlink", "swap"):
        rows.append([case, 2, "", "Inputs\n"])
    rows.append(["format", 3, "", "Denial { component: Colmap, action: Format, reason: NoFormatGrant }\n"])
    for mode, path in (("auto", "None"), ("manual", f'Some("{root / "missing tool"}")')):
        rows.append([mode, 3, "", "Failure { stage: Admission, problem: Denied(Denial { component: Colmap, "
                     f"action: Invoke({path}), reason: NoInvocationGrant" + " }) }\n"])
    return rows


def verify_denials(rows, root):
    require(json.dumps(rows, allow_nan=False) == json.dumps(expected(root)), "case, result or denial mismatch")
    require(not (root / "artifacts").exists(), "artifacts despite denial")


def denial_controls(probe, root):
    images = root / "images"
    a, b = (images / name for name in NAMES[:2])
    first, second = a.read_bytes(), b.read_bytes()
    rows = []

    def record(label, mode="inputs"):
        rows.append([label, *capture(probe, root, mode)])

    record("fixed")
    a.write_bytes(first[:-1] + bytes([first[-1] ^ 1]))
    record("changed")
    a.unlink()
    record("missing")
    a.write_bytes(first)
    extra = images / "extra.png"
    extra.write_bytes(first)
    record("extra")
    extra.rename(root / "copy.png")
    a.unlink()
    a.symlink_to(root / "copy.png")
    record("symlink")
    a.unlink()
    a.write_bytes(second)
    b.write_bytes(first)
    record("swap")
    a.write_bytes(first)
    b.write_bytes(second)
    for mode in ("format", "auto", "manual"):
        record(mode, mode)
    path = root / "denials.json"
    path.write_text(json.dumps(rows))
    verify_denials(json.loads(path.read_bytes()), root)
    for row in rows:
        print(*row, end="" if row[-1] else "\n")
    corrupt = [rows[:-1], rows + rows[:1], rows[::-1]]
    for i, row in enumerate(rows):
        for index, value in enumerate(("fake", True, "invented", "contradiction")):
            variant = row.copy()
            variant[index] = value
            corrupt.append(rows[:i] + [variant] + rows[i+1:])
    for variant in corrupt:
        try:
            verify_denials(variant, root)
        except ValueError:
            continue
        raise ValueError("accepted forged capture")
    print(f"Rejected {len(corrupt)} altered captures")


def unit_controls(out):
    subprocess.run([sys.executable, "-B", "tools/test_verify_colmap_job.py"], cwd=ROOT, check=True)
    log = subprocess.check_output(["cargo", "test", "--locked", "--offline", "--workspace",
                                   "--target", TARGET, "--lib", "--", "external::tests::",
                                   "colmap::missing_dependency_is_fatal", "--test-threads=1"], cwd=ROOT)
    (out / "unit.log").write_bytes(log)
    for name in ("external::tests::sparse_pipeline", "colmap::missing_dependency_is_fatal",
                 "external::tests::optional_and_denied_tools_never_discover_or_launch"):
        require(log.splitlines().count(f"test {name} ... ok".encode()) == 1, f"missing unit test {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    parent = ROOT / "target/123"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=parent, prefix="job-"))
    print(out, flush=True)
    probe = build(out)
    root = out / "fixed set"
    pins = generate(root)
    require(PINS.read_text() == "".join(f"{digest}  {name}\n" for name, digest in pins.items()),
            "fixed set identity mismatch")
    verify_views(root, pins)
    if not args.live:
        denial_controls(probe, root)
        verify_views(root, pins)
        unit_controls(out)
        print("PASS #123 local controls only. Live acceptance pending.")
        return
    code, stdout, stderr = capture(probe, root, "live")
    capture_file = root / "result.json"
    raw = json.dumps([code, stdout, stderr]).encode()
    capture_file.write_bytes(raw)
    require(capture_file.read_bytes() == raw, "capture drift")
    if code:
        require(code in (3, 4) and not stdout and stderr, "invalid job failure")
        if code == 3:
            require(stderr == 'Failure { stage: Admission, problem: Denied(Denial { component: Colmap, '
                    'action: Invoke(Some("/opt/homebrew/bin/colmap")), reason: NoInvocationGrant }) }\n'
                    and not (root / "artifacts").exists(), "unexpected denial")
        print(stderr, end="", file=sys.stderr)
        raise SystemExit(code)
    require(not stderr, "unexpected diagnostics")
    verify_views(root, pins)
    from verify_colmap_job import verify_live, mutations
    result = json.loads(stdout, object_pairs_hook=strict_object)
    verify_live(root, result)
    mutations(root, result)
    print("PASS #123 live", (root / "artifacts/metrics.txt").read_text().strip())


if __name__ == "__main__":
    main()
