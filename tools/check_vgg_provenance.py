#!/usr/bin/env python3
"""P0-E3-S2. Audit the pinned Brush tree offline. No model use or release grant."""
import argparse
from datetime import date
import hashlib
from pathlib import Path
import subprocess
import sys
import tomllib

from check_admission import POLICY, WEIGHT, WEIGHT_SHA, check_lock_names, check_policy, digest
from check_deps import GIT, ROOT, read_toml, require

LEDGER = ROOT / "docs/vgg-provenance.toml"
# Freeze the human-readable evidence too. Re-review any change to terms or conclusions.
REVIEW_SHA = "2825b5a47eca73fddd20b65069fcc7ad4f2974ecb76f0443ee60373310e35623"
REV = GIT["brush"][1]
PURPOSES = ("internal", "commercial", "bundle")
ITEMS = ("code", "vgg", "lpips", "remapped", "conversion")


def evidence(row, key, name):
    value = row.get(key)
    require(isinstance(value, str) and value.strip(), f"{name}: missing {key}")


def check_review(raw, policy):
    data = tomllib.loads(raw.decode())
    require(data.get("revision") == REV == policy["revision"], "Brush revision mismatch")
    for name in ITEMS:
        row = data.get(name)
        require(isinstance(row, dict), f"missing entry: {name}")
        for field in ("source", "version", "rights", "reviewer", "decision"):
            evidence(row, field, name)
        require(row.get("reviewed_on") == date(2026, 12, 25),
                f"{name}: missing or invalid reviewed_on")
        for purpose in PURPOSES:
            scope = f"{name}.{purpose}"
            use = row.get(purpose, {})
            evidence(use, "basis", scope)
            require(type(use.get("approved")) is bool, f"{scope}: missing or invalid approval")
            if name == "code" and purpose == "internal":
                require(use["approved"], "source inspection not approved")
            else:
                require(not use["approved"], f"{scope}: no verified grant")
        if name in ("vgg", "lpips", "remapped"):
            for field in ("bytes", "sha256", "version"):
                require(row.get(field) == "unknown", f"{name}: unverified input {field}")
        if name in ("vgg", "lpips"):
            require(row.get("references"), f"{name}: missing written references")
            for ref in row["references"]:
                evidence(data.get("references", {}).get(ref, {}), "url", ref)
    require(data["local_exception"] == {
        "decision": "173/e3241/e3262", "feature": "pensieve-brush/internal-training",
        "sample": "synthetic-97", "scope": "local-synthetic-only",
        "replay": "synthetic-105",
        "steps": "synthetic-128",
        "upstream_grant": False, "load_weights": False, "bundle": False,
    }, "invalid local exception")
    packed = data["conversion"]
    require(packed.get("artifact") == WEIGHT, "conversion: artifact path mismatch")
    require(packed.get("bytes") == 29435648, "conversion: bytes mismatch")
    require(packed.get("sha256") == WEIGHT_SHA, "conversion: sha256 mismatch")
    require(data["remapped"].get("artifact") == "./lpips_vgg_remapped.pth", "wrong conversion input")
    require(digest(raw) == REVIEW_SHA, "unreviewed change to evidence or decision")
    return data


def ordered(source, *steps):
    start = 0
    for step in steps:
        index = source.find(step, start)
        require(index >= 0, f"missing or out of order: {step}")
        start = index + len(step)


def check_references(directory, references):
    """Optional offline replay against archived first-party texts, named by reference key."""
    for name, entry in references.items():
        raw = (directory / name).read_bytes()
        require(len(raw) == entry["bytes"] and digest(raw) == entry["sha256"],
                f"{name}: written evidence changed")
    print(f"OK: {len(references)} archived first-party documents matched")


def check_chain(files):
    root = tomllib.loads(files["Cargo.toml"])["workspace"]["package"]
    require(root["license"] == "Apache-2.0" and root["version"] == GIT["brush"][2],
            "Brush workspace license or version changed")
    for crate in ("brush-train", "lpips", "lpips-convert"):
        manifest = tomllib.loads(files[f"crates/{crate}/Cargo.toml"])
        package = manifest["package"]
        require(package["name"] == crate and package["license"]["workspace"] is True,
                f"{crate}: missing license inheritance")
        if crate != "lpips":
            require(manifest["dependencies"].get("lpips") == {"path": "../lpips"},
                    f"{crate}: expected mandatory lpips dependency")
    ordered(files["crates/brush-train/src/train.rs"], "config.lpips_loss_weight > 0.0",
            "lpips::load_vgg_lpips(device)")
    ordered(files["crates/lpips/src/lib.rs"], "let blocks = [", "VggBlockConfig::new",
            "let heads = [64, 128, 256, 512, 512]", "Conv2dConfig::new([channels, 1], [1, 1])",
            "pub fn load_vgg_lpips", 'include_bytes!("../burn_mapped.bpk")',
            "PACKED_WEIGHTS.to_vec()", ".cast_to_module_dtype()")
    ordered(files["crates/lpips-convert/src/main.rs"], "impl ModuleMapper for CastF16",
            "tensor.cast(DType::F16)", 'PytorchStore::from_file("./lpips_vgg_remapped.pth")',
            "LpipsModel::new(device)", "model.load_from(&mut store)", ".map(&mut CastF16)",
            ".into_record()", '.save("./burn_mapped.bpk")')


def check_brush(brush, data, policy):
    git = ["git", "--no-lazy-fetch", "--no-replace-objects", "-C", brush]
    files = {}
    for path, entry in data["code"]["files"].items():
        raw = subprocess.check_output([*git, "cat-file", "blob", f"{REV}:{path}"])
        require(len(raw) == entry["bytes"] and digest(raw) == entry["sha256"],
                f"{path}: source fingerprint mismatch")
        files[path] = raw.decode()
    require(digest(files["LICENSE"].encode()) == policy["code"]["apache_sha256"],
            "S4 license fingerprint mismatch")
    check_chain(files)
    print(f"OK: Brush {REV} Apache-2.0, brush-train -> lpips -> include_bytes! -> {WEIGHT}")
    paths = subprocess.check_output([*git, "ls-tree", "-rz", "--name-only", REV]).split(b"\0")
    require(not any(p.split(b"/")[-1] == b"lpips_vgg_remapped.pth" for p in paths),
            "unreviewed remapped input found")
    print("OK: converter references lpips_vgg_remapped.pth (absent) -> CastF16 -> burn_mapped.bpk")
    record = data["conversion"]
    spec = f"{REV}:{WEIGHT}"
    blob = subprocess.check_output([*git, "rev-parse", spec], text=True).strip()
    require(blob == record["version"], "unexpected BPK blob")
    size = int(subprocess.check_output([*git, "cat-file", "-s", blob]))
    require(size == record["bytes"], "BPK bytes mismatch")
    # Stream the committed blob directly into SHA-256. No checkout, decoding or temporary copy.
    with subprocess.Popen([*git, "cat-file", "blob", blob], stdout=subprocess.PIPE) as proc:
        sha = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        require(proc.wait() == 0 and sha == record["sha256"], "BPK sha256 mismatch")
    print(f"OK: {size} bytes, sha256={sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--brush", type=Path, default=Path.home() / "Projects/brush")
    parser.add_argument("--references", type=Path, help="verify archived texts named by reference key")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--purpose", choices=("audit", *PURPOSES), default="audit")
    mode.add_argument("--release", action="store_const", dest="purpose", const="bundle")
    args = parser.parse_args()
    policy = read_toml(POLICY)
    check_policy(policy, "mock-11", "internal")
    check_lock_names(read_toml(ROOT / "Cargo.lock")["package"])
    data = check_review(args.ledger.read_bytes(), policy)
    if args.references:
        check_references(args.references, data["references"])
    check_brush(args.brush, data, policy)
    print("BLOCKED: vgg, lpips, remapped and conversion lack verified grants "
          "for internal, commercial and bundle")
    require(args.purpose == "audit", f"{args.purpose}: weight use denied, no verified grant")


if __name__ == "__main__":
    try:
        main()
    except (AttributeError, KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"provenance denied: {error}")
