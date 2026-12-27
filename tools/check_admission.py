#!/usr/bin/env python3
"""P0-E1-S4 internal validation only. Never load a dataset or run a test binary."""
import argparse
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys

from check_deps import (BRUSH_AUX, CRATES, GIT, ROOT, TRAIN_FEATURE, check_manifest,
                        check_packages, metadata, read_toml, require)
from check_upstream import LEDGER, check_boundary, check_ledger
import check_pose_tools

POLICY = ROOT / "docs/build-admission.toml"
OUTPUT = ROOT / "target/admission"
TARGET = "aarch64-apple-darwin"
BRUSH = {"brush-async", "brush-cube", "brush-render", "brush-scan",
         "brush-serde", "brush-serde-macros", "brush-sort"}
TRAIN_BRUSH = BRUSH | BRUSH_AUX | {
    "brush-train", "brush-loss",
    "brush-dataset", "brush-vfs",
}
TRAIN_SAMPLE = "crates/pensieve-brush/src/training.rs"
TRAIN_TARGET = ROOT / "target/internal-training"
TRAIN_OUTPUT = ROOT / "target/admission-training"
FORBIDDEN = {"brush-train", "lpips", "lpips-convert"}
SAMPLE = "crates/pensieve-brush/tests/substitution.rs"
WEIGHT = "crates/lpips/burn_mapped.bpk"
WEIGHT_SHA = "ff80f1f56a24c6021d1e82b9957f92ee9a28d1b2fef4198e8ad1eedfbb93c252"
MODES = {
    "check": ["check"],
    "all": ["check", "--all-targets"],
    "test": ["test", "--no-run"],
    "clippy": ["clippy", "--all-targets"],
}


def digest(data):
    return sha256(data).hexdigest()


def snapshot(path, rows):
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in sorted(rows))
    path.write_text(text, encoding="utf-8")
    return digest(text.encode())


def check_policy(policy, sample, purpose):
    require(purpose in ("internal", "internal-training") and policy["bundle"] is False,
            "distribution or unknown use denied")
    require(policy["target"] == TARGET and policy["units"].keys() == MODES.keys(),
            "unreviewed target or build combination")
    require(sorted(policy["brush"]) == sorted(BRUSH) and policy["revision"] == GIT["brush"][1],
            "unreviewed Brush dependency")
    require(policy["code"]["internal"] == "workspace-checks" and policy["code"]["bundle"] is False,
            "code not cleared for this scope")
    packed = policy["excluded"]["conversion"]
    require((packed["artifact"], packed["bytes"], packed["sha256"]) == (WEIGHT, 29435648, WEIGHT_SHA),
            "incorrect LPIPS reference identity")
    require(policy["excluded"].keys() == {"trainer", "vgg", "lpips", "conversion", "images",
                                          "reference", "dataset", "garden", "mushroom"},
            "incomplete exclusion register")
    for name, item in policy["excluded"].items():
        require(item["internal"] is False and item["bundle"] is False and item["source"].strip()
                and item["reason"].strip(), f"{name}: unapproved input or missing exclusion evidence")
    fixture = policy["sample"]
    training = policy["validation"]
    require(policy["isolation"]["internal-training"] == "local-synthetic-only"
            and training["decision"] == "173/e3241/e3262" and training["feature"] == TRAIN_FEATURE
            and training["sample"] == "synthetic-97" and training["source"] == TRAIN_SAMPLE
            and training["scope"] == "local-synthetic-only" and training["bundle"] is False
            and training["upstream_grant"] is False and training["load_weights"] is False
            and training["units"].keys() == MODES.keys() and training["trees"].keys() == policy["trees"].keys()
            and set(training["brush"]) == TRAIN_BRUSH, "unreviewed local training exception")
    require(digest((ROOT / TRAIN_SAMPLE).read_bytes()) == training["sha256"], "training sample changed")
    require(training["fixtures"] == {
        path: digest((ROOT / path).read_bytes()) for path in
        ("crates/pensieve-brush/src/training/synthetic.rs", "benchmarks/million.rs",
         "crates/pensieve-brush/src/full_step/synthetic.rs", "crates/pensieve-brush/src/full_step/tests.rs",
         "crates/pensieve-brush/src/full_step/refinement.rs", "crates/pensieve-brush/src/full_step/refinement/tests.rs")
    }, "unreviewed synthetic fixtures")
    replay = training["replay"]
    require(replay == {"sample": "synthetic-105", "source": "benchmarks/yield_scheduling.rs",
                       "sha256": digest((ROOT / "benchmarks/yield_scheduling.rs").read_bytes())},
            "unreviewed replay sample")
    steps = training["steps"]
    require(steps == {"sample": "synthetic-128", "source": "crates/pensieve-brush/src/full_step.rs",
                      "sha256": digest((ROOT / "crates/pensieve-brush/src/full_step.rs").read_bytes())},
            "unreviewed training steps")
    allowed = (training["sample"], replay["sample"], steps["sample"]) if purpose == "internal-training" else ("mock-11",)
    require(sample in allowed and fixture["id"] == "mock-11", f"sample {sample!r} not cleared")
    require(fixture["internal"] == "substitution" and fixture["bundle"] is False
            and fixture.get("basis") == "project-inline-integers" and fixture["source"] == SAMPLE,
            "sample requires local provenance and substitution-only approval")
    require(digest((ROOT / SAMPLE).read_bytes()) == fixture["sha256"], "sample content changed")
    return check_pose_tools.check_review(policy)


def check_names(names, *, training=False):
    denied = {"lpips-convert"} if training else FORBIDDEN
    banned = denied.intersection(names)
    require(not banned, f"unapproved weight dependency: {sorted(banned)}")
    expected = TRAIN_BRUSH if training else BRUSH
    require({n for n in names if n.startswith("brush-") or n in BRUSH_AUX} == expected,
            "Brush package set changed")


def check_lock_names(lock):
    # The lock covers both profiles. Never use its union to admit default build artifacts.
    names = [p["name"] for p in lock]
    for name in sorted(FORBIDDEN):
        require(names.count(name) == int(name in TRAIN_BRUSH),
                f"unapproved weight dependency: {[name]}")
    check_names(set(names), training=True)


def local_inputs(root):
    # Include untracked build inputs and fixtures, including newly discovered Cargo targets.
    paths = [root / "Cargo.toml", root / "rust-toolchain.toml"]
    for folder in ("apps", "crates", "tests", "benchmarks", ".cargo"):
        directory = root / folder
        require(not directory.is_symlink(), f"unexpected symlink: {directory}")
        for path in directory.rglob("*"):
            require(not path.is_symlink(), f"unexpected symlink: {path}")
            if not path.is_dir() and path.name != ".DS_Store":
                require(path.is_file(), f"unexpected input: {path}")
                paths.append(path)
    return [(str(p.relative_to(root)), digest(p.read_bytes())) for p in paths]


def licenses(packages):
    for p in packages:
        if not p["source"]:
            continue
        basis = p["license"]
        if not basis and p["license_file"]:
            path = Path(p["manifest_path"]).parent / p["license_file"]
            basis = f'{p["license_file"]} sha256={digest(path.read_bytes())}'
        require(basis, f'{p["name"]}: missing code license evidence')
        yield p["name"], p["version"], p["source"], basis


def verify_payload(data):
    require(len(data) == 29435648 and digest(data) == WEIGHT_SHA, "invalid LPIPS reference bytes")
    return data


def check_artifact(path, payload):
    # Scan complete files, including resource sections. No assumption about filename or alignment.
    with path.open("rb") as file:
        size = path.stat().st_size
        # Cargo check produces empty metadata for binary/test targets.
        require(size > 0 or path.suffix == ".rmeta", f"empty artifact: {path}")
        if size >= len(payload):
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                require(data.find(payload) < 0, f"embedded LPIPS payload: {path}")


def preflight(policy):
    lock = read_toml(ROOT / "Cargo.lock")["package"]
    check_lock_names(lock)
    check_packages(lock, locked=True)
    check_manifest(read_toml(ROOT / "Cargo.toml"))
    ledger = read_toml(LEDGER)
    check_ledger(ledger)
    require(ledger["head"] == policy["revision"], "unreviewed Brush maintenance revision")
    require(digest((ROOT / "Cargo.lock").read_bytes()) == policy["lock_sha256"], "lock changed")
    inputs = snapshot(OUTPUT / "inputs.jsonl", local_inputs(ROOT))
    require(inputs == policy["inputs_sha256"], f"unreviewed workspace inputs or samples: {inputs}")
    rust = subprocess.check_output(["rustc", "-vV"], cwd=ROOT, text=True).splitlines()
    require(f"host: {TARGET}" in rust and "release: 1.100.0" in rust, "unreviewed host or compiler")
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS",
                "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"):
        require(not os.environ.get(key), f"unreviewed compiler flags: {key}")
    graph = metadata()
    check_boundary(graph, lock)
    packages = {p["id"]: p for p in graph["packages"]}
    required = TRAIN_BRUSH | CRATES.keys() | {"burn", "cubecl", "cubek", "wgpu", "naga"}
    declarations = {p["name"]: p["license"] for p in packages.values() if p["name"] in required}
    require(declarations.keys() == required and declarations == policy["code"]["declarations"],
            "missing or changed dependency license declaration")
    basis = snapshot(OUTPUT / "licenses.jsonl", licenses(packages.values()))
    require(basis == policy["code"]["licenses_sha256"], f"license inventory changed: {basis}")
    brush = next(p for p in packages.values() if p["name"] == "brush-render")
    checkout = Path(brush["manifest_path"]).parents[2]
    require(digest((checkout / "LICENSE").read_bytes()) == policy["code"]["apache_sha256"],
            "Brush license mismatch")
    sources = [(str(p.relative_to(checkout)), digest(p.read_bytes()))
               for name in TRAIN_BRUSH for p in (checkout / "crates" / name).rglob("*") if p.is_file()]
    actual = snapshot(OUTPUT / "brush.jsonl", sources)
    require(actual == policy["code"]["sources_sha256"], f"unreviewed Brush sources: {actual}")
    payload = verify_payload((checkout / WEIGHT).read_bytes())
    print(f"OK: lock, workspace inputs, licenses, Brush reference {WEIGHT} {len(payload)} {WEIGHT_SHA}")
    return packages, payload


def cargo(args, log, *, training=False):
    cmd = ["cargo", *args, "--locked", "--offline", "--workspace", "--target", TARGET]
    if training:
        cmd.extend(["--features", TRAIN_FEATURE])
    if args[0] != "tree":
        directory = TRAIN_TARGET if training else ROOT / "target"
        require(directory.resolve() == directory and not directory.is_symlink(), "redirected output")
        cmd.extend(["--target-dir", str(directory)])
    if args[0] == "clippy":
        cmd.extend(["--", "-D", "warnings"])
    print("+", *cmd, flush=True)
    with log.open("wb") as out:
        result = subprocess.run(cmd, cwd=ROOT, stdout=out)
    print(f"exit={result.returncode} {log}")
    result.check_returncode()


def verify_tree(tree, edges, expected, *, training=False):
    # --prefix depth prints the depth immediately before the real package name.
    names = {line.split()[0].lstrip("0123456789") for line in tree.splitlines() if line.strip()}
    check_names(names, training=training)
    actual = digest(tree.replace(str(ROOT), "$ROOT").encode())
    require(actual == expected, f"{edges} target graph or feature drift: {actual}")


def check_tree(edges, expected, *, training=False):
    path = (TRAIN_OUTPUT if training else OUTPUT) / f"tree-{edges}.txt"
    cargo(["tree", "--prefix", "depth", "--edges", edges, "--format", "{p} {f}"], path, training=training)
    verify_tree(path.read_text(), edges, expected, training=training)


def compiled_units(messages, packages, *, require_executables=False, training=False):
    rows, paths = [], set()
    for message in messages:
        if message["reason"] != "compiler-artifact":
            continue
        p = packages[message["package_id"]]
        target = message["target"]
        rows.append((p["name"], p["version"], target["kind"], target["name"],
                     message["profile"]["test"], sorted(message["features"])))
        require(message["filenames"], f'missing outputs for {p["name"]}')
        if require_executables and message["profile"]["test"]:
            require(message["executable"], f'missing test executable for {target["name"]}')
        paths.update(map(Path, message["filenames"]))
        if message["executable"]:
            paths.add(Path(message["executable"]))
    check_names({row[0] for row in rows}, training=training)
    for row in rows:
        if row[0] == "pensieve-brush":
            require(("internal-training" in row[-1]) == training, "unexpected training feature")
    require(paths, "no actual build output")
    return rows, paths


def check_build(mode, expected, packages, payload, *, training=False):
    output = TRAIN_OUTPUT if training else OUTPUT
    path = output / f"cargo-{mode}.jsonl"
    cargo([*MODES[mode], "--message-format=json"], path, training=training)
    with path.open() as log:
        rows, paths = compiled_units(map(json.loads, log), packages, require_executables=mode == "test",
                                     training=training)
    actual = snapshot(output / f"units-{mode}.jsonl", rows)
    require(actual == expected, f"{mode}: unreviewed packages, targets or features: {actual}")
    for artifact in sorted(paths):
        real = artifact.resolve(strict=True)
        require(real.is_relative_to(ROOT / "target") and real.is_relative_to(TRAIN_TARGET) == training,
                f"mixed output directories: {artifact}")
        if not training:
            check_artifact(artifact, payload)
    if training and mode == "test":
        for name in ("pensieve_brush", "verdict"):
            with path.open() as log:
                probe, = [Path(m["executable"]) for m in map(json.loads, log)
                          if m.get("target", {}).get("name") == name and m.get("executable")]
            with probe.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                offset = data.find(payload)
                require(offset >= 0, f"expected LPIPS positive control absent from {name}")
                print(f"OK: local only {probe} full BPK at {offset}, sha256={digest(data)}")
    scope = "local training only" if training else "without reference payload"
    print(f"OK: {mode} {len(rows)} units {actual}, {len(paths)} files {scope}")


def audit_build(policy, training):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if training:
        TRAIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    profile = policy["validation"] if training else policy
    packages, payload = preflight(policy)
    for edges in ("normal,build", "normal,build,dev"):
        check_tree(edges, profile["trees"][edges], training=training)
    for mode in MODES:
        check_build(mode, profile["units"][mode], packages, payload, training=training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="mock-11")
    parser.add_argument("--purpose", default="internal")
    args = parser.parse_args()
    policy = read_toml(POLICY)
    check_policy(policy, args.sample, args.purpose)
    training = args.purpose == "internal-training"
    if training:
        import check_vgg_provenance as vgg
        vgg.check_review(vgg.LEDGER.read_bytes(), policy)
    audit_build(policy, training)
    print(f"OK: {TARGET} {args.purpose} {args.sample} only. No distribution.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, AttributeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"admission denied: {error}")
