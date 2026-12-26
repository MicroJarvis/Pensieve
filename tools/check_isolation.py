#!/usr/bin/env python3
"""P0-E3-S3. Audit the internal no-weight build. Never issue a distribution grant."""
import argparse
import json
import mmap
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

import check_admission as s4
import check_attribution as attribution
import check_pose_tools
import check_vgg_provenance as vgg
from check_deps import ROOT, read_toml, require

OUTPUT = ROOT / "target/isolation"
DECISIONS = {
    "internal": "weight-free-validation",
    "training": "blocked-mandatory-lpips",
    "internal-training": "local-synthetic-only",
    "external": "blocked-distribution",
    "installer": "blocked-bundle",
}
BINARIES = {"pensieve-cli", "pensieve-studio"}
INSTALLED_BINARIES = {f"bin/{name}" for name in BINARIES}


def check_scope(policy, review, purpose, contains_weights):
    require(policy["isolation"] == DECISIONS, "unreviewed isolation decision")
    require(purpose in DECISIONS, "unknown purpose")
    if purpose == "internal-training":
        require(contains_weights and review["local_exception"]["scope"] == DECISIONS[purpose],
                "internal-training requires explicit weight declaration")
        return
    if purpose == "training":
        raise ValueError("training: brush-train requires lpips even with zero loss weight. "
                         "Only explicit internal-training on synthetic-97, synthetic-105 or synthetic-128 is reviewed")
    if contains_weights:
        scope = "internal" if purpose == "internal" else "bundle"
        missing = [name for name in vgg.ITEMS if name != "code" and not review[name][scope]["approved"]]
        require(not missing, f"{purpose}: missing {scope} weight grants for {', '.join(missing)}")
        raise ValueError("weighted build outside reviewed profile")
    require(purpose == "internal", f"{purpose}: {DECISIONS[purpose]}, S4 bundle=false and "
            "attribution incomplete even without weights")


def signatures(payload):
    # Do not persist the reference or the probes. A partial hit is also a veto.
    result = {"full BPK": payload}
    for offset in (4096, len(payload) // 2, len(payload) - 4096):
        result[f"BPK window at {offset}"] = memoryview(payload)[offset:offset + 64]
    return result


def scan(data, probes, label, start=0, end=None):
    for name, probe in probes.items():
        hit = data.find(probe, start, len(data) if end is None else end)
        require(hit == -1, f"{label}: embedded LPIPS {name} at byte {hit}")


def sections(path, data, probes):
    # The only approved executable format is a thin arm64 Mach-O.
    require(data[:8] == bytes.fromhex("cffaedfe0c000001"), f"unexpected executable: {path}")
    output = subprocess.check_output(["otool", "-l", path], text=True)
    parts = output.split("\nSection\n")[1:]
    count = sum(int(line.split()[1]) for line in output.splitlines() if line.strip().startswith("nsects "))
    require(len(parts) == count, f"incomplete section inventory: {path}")
    rows = []
    for part in parts:
        fields = dict(line.split() for line in part.splitlines()[:5])
        name = fields["segname"] + "," + fields["sectname"]
        start, size = int(fields["offset"]), int(fields["size"], 16)
        if not start or not size:  # no file bytes (e.g. __bss)
            continue
        require(start + size <= len(data), f"invalid section range: {name}")
        scan(data, probes, f"{path.name} section {name}", start, start + size)
        rows.append((name, start, size))
    require(any(name == "__TEXT,__text" for name, _, _ in rows), f"missing sections: {path}")
    return rows


def scan_file(path, probes, stage, executable=False):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size,
            f"{stage}: missing, empty or non-regular file {path}")
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        ranges = sections(path, data, probes) if executable else []
        scan(data, probes, f"{stage} {path}")  # also headers, padding, cross-section and trailing bytes
        return len(data), s4.digest(data), ranges


def build(policy, packages, probes):
    path = OUTPUT / "cargo-build.jsonl"
    s4.cargo(["build", "--message-format=json"], path)
    with path.open() as log:
        messages = list(map(json.loads, log))
    rows, paths = s4.compiled_units(messages, packages)
    actual = s4.snapshot(OUTPUT / "units-build.jsonl", rows)
    require(actual == policy["units"]["check"], f"unexpected build units or features: {actual}")
    binaries = {m["target"]["name"]: Path(m["executable"]) for m in messages
                if m["reason"] == "compiler-artifact" and m["executable"]}
    require(binaries.keys() == BINARIES, "unexpected executable set")
    records = {p: scan_file(p, probes, "compiled", p in binaries.values()) for p in sorted(paths)}
    s4.snapshot(OUTPUT / "artifacts.jsonl", [(str(p), *record) for p, record in records.items()])
    print(f"OK: {len(rows)} units {actual}, {len(records)} files including all executable sections")
    for name, binary in binaries.items():
        print(f"OK: {name} {records[binary][0]} bytes, {len(records[binary][2])} file-backed sections")
    contents = {f"bin/{name}": binary for name, binary in binaries.items()}
    for source in attribution.CANDIDATE.iterdir():
        records[source] = scan_file(source, probes, "attribution")
        contents[f"notices/{source.name}"] = source
    return contents, {name: records[source][:2] for name, source in contents.items()}


def unpack(archive, install, expected, probes, policy, review):
    length, digest, _ = scan_file(archive, probes, "archive")
    inventory = [(archive.name, length, digest)]
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        excluded = {Path(review[key]["artifact"]).name for key in ("conversion", "remapped")}
        if any(Path(n).name in excluded for n in names):
            check_scope(policy, review, "installer", True)
        require(sorted(names) == sorted(expected), "archive inventory changed")
        for item in package.infolist():
            name = item.filename
            size, sha = expected[name]
            require(stat.S_ISREG(item.external_attr >> 16) and item.file_size == size,
                    f"archive type or size changed: {name}")
            raw = package.read(item)
            scan(raw, probes, f"archive member {name}")
            require(s4.digest(raw) == sha, f"archive digest changed: {name}")
            inventory.append((name, len(raw), sha))
            dest = install / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(raw)
    print(f"OK: archive and {len(names)} decompressed members match the scanned inputs")
    return inventory


def check_install(install, expected, probes):
    require(install.is_dir() and not install.is_symlink(), "invalid installation root")
    actual = {}
    for path in install.rglob("*"):
        require(not path.is_symlink(), f"installation symlink: {path}")
        name = path.relative_to(install).as_posix()
        if path.is_dir():
            require(name in ("bin", "notices"), f"unexpected installation directory: {name}")
        else:
            actual[name] = scan_file(path, probes, "installed", name in INSTALLED_BINARIES)[:2]
    require(actual == expected, "installation inventory or digest changed")
    print(f"OK: {len(actual)} installed files rescanned, identical sizes and SHA-256")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", required=True, choices=DECISIONS)
    parser.add_argument("--contains-weights", action="store_true", help="declare weighted input")
    parser.add_argument("--sample", default="mock-11")
    parser.add_argument("--pose-tool", help="declare a requested tool payload (denied)")
    parser.add_argument("--brush", type=Path, default=Path.home() / "Projects/brush")
    args = parser.parse_args()
    policy = read_toml(s4.POLICY)
    training = args.purpose == "internal-training"
    pose_review = s4.check_policy(policy, args.sample, args.purpose if training else "internal")
    if args.pose_tool is not None:
        check_pose_tools.authorize(pose_review, args.pose_tool, "bundle")
    review = vgg.check_review(vgg.LEDGER.read_bytes(), policy)
    vgg.check_brush(args.brush, review, policy)
    check_scope(policy, review, args.purpose, args.contains_weights)
    attribution.verify(attribution.CANDIDATE)
    if training:
        s4.audit_build(policy, training=True)
        print("OK: isolated local synthetic validation. No archive or installation.")
        return
    s4.OUTPUT.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    packages, payload = s4.preflight(policy)
    for edges in ("normal,build", "normal,build,dev"):
        s4.check_tree(edges, policy["trees"][edges])
    probes = signatures(payload)
    contents, expected = build(policy, packages, probes)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        archive, install = Path(tmp) / "simulation.zip", Path(tmp) / "unpacked"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as package:
            for name, source in sorted(contents.items()):
                package.write(source, name)
        inventory = unpack(archive, install, expected, probes, policy, review)
        s4.snapshot(OUTPUT / "archive.jsonl", inventory)
        actual = check_install(install, expected, probes)
        s4.snapshot(OUTPUT / "installed.jsonl", [(name, *entry) for name, entry in actual.items()])
    print("OK: default weight-free build. General training, external distribution and installers blocked.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, AttributeError, TypeError, OSError, ValueError, tarfile.TarError,
            zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"isolation denied: {error}")
