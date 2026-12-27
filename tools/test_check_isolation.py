#!/usr/bin/env python3
"""Run independent vetoes in child processes. Never write reference bytes to a fixture."""
import argparse
import mmap
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import zipfile

import check_isolation as gate
from check_deps import ROOT, metadata, read_toml, require


def original():
    brush = next(p for p in metadata()["packages"] if p["name"] == "brush-render")
    path = Path(brush["manifest_path"]).parents[2] / gate.s4.WEIGHT
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        probes = gate.signatures(gate.s4.verify_payload(raw))
        print(f"read-only reference {len(raw)} bytes {gate.s4.digest(raw)}")
        for name in probes:
            try:
                gate.scan_file(path, {name: probes[name]}, "reference")
            except ValueError as error:
                require(f"embedded LPIPS {name} at byte" in str(error), str(error))
                print(error)
            else:
                raise ValueError(f"missed {name}")
        probes.clear()


def fixture(case, root):
    policy = read_toml(gate.s4.POLICY)
    review = gate.vgg.check_review(gate.vgg.LEDGER.read_bytes(), policy)
    gate.check_scope(policy, review, "internal", False)
    gate.check_scope(policy, review, "internal-training", True)
    if case == "approval":
        policy["isolation"]["installer"] = "approved"
        return gate.check_scope(policy, review, "internal", False)
    if case in ("tree", "feature"):
        tree = "".join(f"1{name} v1.0.0 default\n" for name in sorted(gate.s4.BRUSH))
        changed = tree + "12lpips v1.0.0 default\n" if case == "tree" else tree.replace("default", "extra")
        return gate.s4.verify_tree(changed, "normal,build", gate.s4.digest(tree.encode()))

    # Repetition forces DEFLATE to encode the marker instead of storing a raw block.
    marker = random.Random(103).randbytes(257) * 64
    probes = gate.signatures(marker)
    dirty = b"odd" + marker + b"suffix"
    source = root / "anonymous"
    if case == "section":
        source.write_bytes(b"odd" + marker[4096:4160] + b"suffix")
        binary = root / "probe"
        subprocess.run(["clang", "-x", "c", "-", "-o", binary, f"-Wl,-sectcreate,__DATA,__fixture,{source}"],
                       input=b"int main(void) { return 0; }", check=True)
        return gate.scan_file(binary, probes, "compiled", executable=True)
    if case == "continuous":
        source.write_bytes(dirty)
        return gate.scan_file(source, probes, "compiled")

    archive, install = root / "package.zip", root / "installed"
    name = "notices/anonymous"
    clean = b"a" * len(dirty)
    expected = {name: (len(clean), gate.s4.digest(clean))}
    source.write_bytes(dirty if case == "compressed" else clean)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as package:
        package.write(source, name)
        if case == "unauthorized":
            package.writestr("resources/burn_mapped.bpk", b"synthetic unapproved weights")
        if case == "extra":
            package.writestr("unexpected", b"unknown")
    gate.unpack(archive, install, expected, probes, policy, review)
    if case == "installed":
        (install / name).write_bytes(dirty)
    if case == "symlink":
        (install / "link").symlink_to(source)
    gate.check_install(install, expected, probes)


def controls(brush):
    original()

    def run(args, reason):
        result = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, text=True, capture_output=True)
        print(*args, f"exit={result.returncode}", result.stderr.strip(), flush=True)
        require(result.returncode == int(bool(reason)) and reason in result.stderr
                and "Traceback" not in result.stderr, f"expected {reason!r}, got {result}")

    for case, reason in {
        "clean": "",
        "approval": "unreviewed isolation decision",
        "unauthorized": "installer: missing bundle weight grants for vgg, lpips, remapped, conversion",
        "tree": "unapproved weight dependency: ['lpips']",
        "feature": "target graph or feature drift",
        "section": "section __DATA,__fixture: embedded LPIPS BPK window at 4096",
        "continuous": "anonymous: embedded LPIPS full BPK at byte 3",
        "compressed": "archive member notices/anonymous: embedded LPIPS full BPK at byte 3",
        "installed": "installed/notices/anonymous: embedded LPIPS full BPK at byte 3",
        "extra": "archive inventory changed",
        "symlink": "installation symlink",
    }.items():
        run([__file__, "--fixture", case], reason)
    cmd = [gate.__file__, "--brush", brush, "--purpose"]
    for purpose, reason in [("training", "brush-train requires lpips"),
                            ("external", "blocked-distribution"), ("installer", "blocked-bundle")]:
        run([*cmd, purpose], reason)
    run([*cmd, "internal-training", "--sample", "synthetic-97"], "explicit weight declaration")
    run([*cmd, "internal-training", "--sample", "synthetic-105"], "explicit weight declaration")
    run([*cmd, "internal-training", "--sample", "synthetic-128"], "explicit weight declaration")
    run([*cmd, "external", "--sample", "synthetic-128", "--contains-weights"], "not cleared")
    run([*cmd, "external", "--sample", "synthetic-105", "--contains-weights"], "not cleared")
    run([*cmd, "internal-training", "--contains-weights"], "sample 'mock-11' not cleared")
    run([*cmd, "internal-training", "--sample", "garden.ply", "--contains-weights"], "not cleared")
    run([*cmd, "external", "--sample", "synthetic-97", "--contains-weights"], "not cleared")
    for purpose in ("internal", "external", "installer"):
        run([*cmd, purpose, "--contains-weights"], "weight grants for vgg, lpips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brush", type=Path, default=Path.home() / "Projects/brush")
    parser.add_argument("--fixture", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture is None:
        controls(args.brush)
    else:
        try:
            with tempfile.TemporaryDirectory() as temp:
                fixture(args.fixture, Path(temp))
        except ValueError as error:
            sys.exit(f"isolation denied: {error}")
