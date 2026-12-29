#!/usr/bin/env python3
"""P2-E1-S3. Offline capability checks only. Never probe or acquire a tool."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from check_deps import REGISTRY, ROOT, read_toml, require

CRATE = ROOT / "crates/pensieve-reconstruction"
LEDGER = CRATE / "src/pose-tools.json"
EXTERNAL = {"COLMAP", "GLOMAP", "LoopMap", "FFmpeg"}
LIBRARIES = {"image", "png", "tiff", "zune-jpeg", "zune-core",
             "fax", "weezl", "fdeflate", "flate2", "miniz_oxide"}
COMPONENTS = EXTERNAL | LIBRARIES | {"Pensieve"}
ACTIONS = {"invoke", "format", "bundle", "download"}
FIELDS = {"component", "version", "source", "inputs", "runtime", "license",
          "evidence", "evidence_sha256", "reviewed", "reviewer", "pending"}


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate field {key}")
        obj[key] = value
    return obj


def check_decisions(row):
    name = row["component"]
    actions = row.get("actions")
    require(isinstance(actions, dict) and actions.keys() == ACTIONS,
            f"{name}: incomplete action register")
    # A source license, a URL, or another row's approval is never a binary grant.
    invocation = "pending" if name in EXTERNAL else "denied"
    fmt = "internal-raster" if name in LIBRARIES else "pending"
    if name == "Pensieve":
        fmt = "synthetic-v1"
    if name == "LoopMap":
        invocation, fmt = "personal-offline-125", "same-job-npz-125"
    for action, state in (("invoke", invocation), ("format", fmt),
                          ("bundle", "pending"), ("download", "denied")):
        require(actions[action] == state, f"{name}.{action}: no verified grant for change")


def check_libraries(rows):
    # Only the IO manifest requests WebP for lossless SOG textures.
    raster = ["png", "jpeg", "tiff"]
    for crate, features in ((CRATE, raster), (ROOT / "crates/pensieve-io", [*raster, "webp"])):
        image = read_toml(crate / "Cargo.toml")["dependencies"]["image"]
        require(rows["image"]["version"] == "0.25.10" and
                image == {"version": "=0.25.10", "default-features": False, "features": features},
                f"{crate.name}: unreviewed image features or version")
    lock = read_toml(ROOT / "Cargo.lock")["package"]
    attribution = ROOT / "docs/attribution"
    with (attribution / "packages.jsonl").open(encoding="utf-8") as records:
        packages = {p["id"]: p for p in map(json.loads, records)}
    with (attribution / "texts.jsonl").open(encoding="utf-8") as records:
        texts = {p["sha256"]: p for p in map(json.loads, records)}
    for name in sorted(LIBRARIES):
        row = rows[name]
        matches = [p for p in lock if p["name"] == name]
        require(len(matches) == 1, f"{name}: missing or ambiguous lock entry")
        package = matches[0]
        version = row["version"]
        record = packages.get(f"{name}@{version}", {})
        material = row["evidence"].rsplit("/", 1)[-1]
        require(package["version"] == version and package["source"] == REGISTRY
                and record.get("source") == REGISTRY and record.get("checksum") == package["checksum"]
                and record.get("cargo_license") == row["license"]
                and record.get("materials", {}).get(material) == row["evidence_sha256"],
                f"{name}: lock or attribution evidence mismatch")
        text = texts.get(row["evidence_sha256"])
        require(text and text["encoding"] == "utf-8"
                and sha256(text["text"].encode()).hexdigest() == row["evidence_sha256"],
                f"{name}: missing or altered license text")


def check_review(policy, ledger=LEDGER, references=None):
    raw = ledger.read_bytes()
    entries = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(entries, list), "expected a pose tool register")
    rows = {}
    for row in entries:
        require(isinstance(row, dict), "invalid pose tool entry")
        name = row.get("component")
        require(name in COMPONENTS and name not in rows, f"unknown or duplicate component {name}")
        for field in sorted(FIELDS):
            require(isinstance(row.get(field), str) and row[field].strip(), f"{name}: missing {field}")
        require(row.keys() == FIELDS | {"actions"}, f"{name}: unexpected or missing fields")
        date = "2026-12-26" if name == "LoopMap" else "2026-12-25"
        require(row["reviewed"] == date, f"{name}: unreviewed date")
        check_decisions(row)
        rows[name] = row
    require(rows.keys() == COMPONENTS, f"missing entries: {sorted(COMPONENTS - rows.keys())}")
    require(sha256(raw).hexdigest() == policy["pose_tools_sha256"], "unreviewed pose tool evidence")
    fixture = (CRATE / "src/fixture.json").read_bytes()
    require(sha256(fixture).hexdigest() == rows["Pensieve"]["evidence_sha256"],
            "unreviewed synthetic result")
    check_libraries(rows)
    if references is not None:
        for name in sorted(EXTERNAL):
            row = rows[name]
            key = row["evidence"].removeprefix("https://github.com/").replace("/blob/", "/")
            source = references / key.replace("/", "-")
            require(sha256(source.read_bytes()).hexdigest() == row["evidence_sha256"],
                    f"{name}: upstream license changed")
        print("OK: four archived upstream license texts matched")
    return rows


def research_review(action, local):
    """Additional host, runtime and same-job checks belong to the #125 supervisor."""
    require(action in ("invoke", "format"), "restricted action")
    policy = read_toml(ROOT / "docs/build-admission.toml")
    require(policy["pose_tools_sha256"] ==
            "63ff3c05675a69c0c7547ebb6d849dcf649f34fac774b3e73a8190ea03745b57",
            "unreviewed research register")
    rows = check_review(policy)
    require(len(local) == 32 and sha256(local).hexdigest() ==
            "bd94fcbff712d17a4c39bfdb4fd7791a413df3974c1588764186de8647c44533",
            "local research permission required")
    return rows["LoopMap"]["actions"][action]


def authorize(rows, name, action, path=None):
    require(name in rows and action in ACTIONS, "unknown component or action")
    require(path is None or action == "invoke", "manual path requires invocation review")
    if action == "invoke":
        origin = "manual path" if path is not None else "discovery"
        raise ValueError(f"{name}.invoke: no invocation grant ({origin})")
    if action in ("bundle", "download"):
        raise ValueError(f"{name}.{action}: no redistribution grant")
    scope = rows[name]["actions"]["format"]
    require(scope in ("internal-raster", "synthetic-v1"), f"{name}.format: no format grant")
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--references", type=Path, help="local archive of upstream license texts")
    parser.add_argument("--component")
    parser.add_argument("--action")
    parser.add_argument("--path", type=Path)
    args = parser.parse_args()
    rows = check_review(read_toml(ROOT / "docs/build-admission.toml"), args.ledger, args.references)
    if any(v is not None for v in (args.component, args.action, args.path)):
        scope = authorize(rows, args.component, args.action, args.path)
        print(f"OK: {args.component}.{args.action} limited to {scope}")
    else:
        print(f"OK: {len(rows)} reviewed entries. No generic executable, download or bundle grants.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, AttributeError, OSError, ValueError) as error:
        sys.exit(f"pose admission denied: {error}")
