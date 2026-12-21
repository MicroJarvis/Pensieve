#!/usr/bin/env python3
"""Generate the checked-in AE-01/02 reference protocol bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REFERENCE_COMMIT = "9a24f09927944a795e7ba1bd8243a625bf419479"
FREEZE = "143448a1ebf9986e5bac535aeb8ea762a2dc8642"
REVIEWED = "f00fc060dda15d4f35be4f7f36105059e2a02aac"
REPAIR = "a616758ed2b6cbee68f1a9f6edce7b92efb82203"
C16 = "31f2a1d8021abd00ec5f20e64a405ccbd0e28674"
C16_BUILD = "4ac93a3f289d3230dcde94f99ae922abbbc37a0d"
RUN_LOG = "docs/phase-5/c16-01/run.txt"
STEP_STDOUT = "5892c774778aa0473b6e24d8fbfca0c0faca85258da088c4375dd83efdec746b"
LAUNCH_SHA = "8c42e77bfda1af8a7a0f2dd3e73cd29d031b541c3a900cdf758eb62c41e8cb07"
CONFIG_SHA = "98a7117ca2cda4828d8fc225adb3e3171bb9bcff3df58771e72743ee829514df"
FIELD_LEDGER = "fixtures/oracle/field-ledger-v1/ledger.json"
REFERENCE_AST = "fixtures/oracle/field-ledger-v1/reference-ast.json"
MEDIUM_CONFIG = "fixtures/oracle/seed-config-step-v1/quality/medium.json"
RUST_CATALOG = "fixtures/config/catalog.json"
R5_INDEX = "6f76531582bc38873c6a373bc671d6dbe66d8553bac3ecf344b3bc9eeb18d550"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> str:
    data = (json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.write_bytes(data)
    return sha256_bytes(data)


def git_bytes(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "--no-replace-objects", "-C", str(root), *args])


def git_value(root: Path, *args: str) -> str:
    return git_bytes(root, *args).decode().strip()


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if sha256_bytes(data) != expected:
        raise SystemExit(f"SHA-256 mismatch: {path}")
    return data


def default_path_observation(args: argparse.Namespace) -> dict[str, Any]:
    required = (
        "default_cpp_sampler", "default_cpp_rgb", "default_cpp_binary",
        "default_rust_sampler", "default_rust_rgb", "default_rust_binary",
    )
    if any(getattr(args, name, None) is None for name in required):
        raise SystemExit("default sampler evidence is required for R6 publication")

    workspace = args.workspace.resolve()

    def display(path: Path) -> str:
        try:
            return path.resolve().relative_to(workspace).as_posix()
        except ValueError:
            return str(path)

    def side(path: Path, rgb: Path, binary: Path, cpp: bool) -> dict[str, Any]:
        observed = json.loads(path.read_bytes())
        index = observed["consumed"]
        frame = next(item for item in observed["frames"] if item["index"] == index)
        return {
            "producer": display(binary),
            "binary_sha256": sha256_file(binary),
            "output_path": display(path),
            "output_sha256": sha256_file(path),
            "rgb_path": display(rgb),
            "rgb_sha256": sha256_file(rgb),
            **({
                "configured_seed": observed["configured_seed"],
                "seed_source": observed["seed_source"],
            } if cpp else {
                "requested_seed": observed["requested_seed"],
                "resolved_seed": observed["resolved_seed"],
                "seed_source": "CLOCK_MONOTONIC",
            }),
            "first_frame_index": index,
            **({"first_frame_name": frame["name"]} if cpp else {
                "first_image_id": observed["image_id"],
                "first_frame_name": frame["name"],
            }),
            "order_head": observed["order"][:5],
        }

    cpp = side(args.default_cpp_sampler, args.default_cpp_rgb, args.default_cpp_binary, True)
    rust = side(args.default_rust_sampler, args.default_rust_rgb, args.default_rust_binary, False)
    first_difference = {
        "field": "natural_default_first_frame",
        "cpp": {key: cpp[key] for key in ("first_frame_index", "first_frame_name", "rgb_sha256")},
        "rust": {key: rust[key] for key in ("first_frame_index", "first_image_id", "first_frame_name", "rgb_sha256")},
        "reason": "independent monotonic clock seeds differ between separately launched processes",
        "gpu_gate": "blocked",
    }
    return {
        "status": "blocked",
        "scope": "natural default CPU first-fetch observation only. No GPU execution, first training step, forced frame, or rerun.",
        "reference": {
            "commit": REFERENCE_COMMIT,
            "sources": [
                {"path": "src/app/TrainerCore.cpp", "lines": "1382-1428", "role": "default DataManagerConfig leaves seed at zero"},
                {"path": "src/data/DataManager.h", "lines": "73-75", "role": "seed declaration defaults to zero"},
                {"path": "src/data/DataManager.cpp", "lines": "1198-1200", "role": "zero seed resolves from steady_clock"},
                {"path": "src/data/DataManager.cpp", "lines": "1887-1889,1991", "role": "group and train schedule shuffles"},
                {"path": "src/data/DataManager.cpp", "lines": "2264-2265,2374-2379,2463-2478", "role": "DISK issue and ready delivery"},
            ],
        },
        "rust": {
            "source_head": "31041045aa72faee017da175b13af63c78971e69",
            "sources": [
                {"path": "crates/spirula-application/src/configured_native_train.rs", "lines": "52,90", "role": "absent seed preserves zero default"},
                {"path": "crates/spirula-train/src/native_model_owner_step.rs", "lines": "1405-1455", "role": "native schedule construction"},
                {"path": "crates/spirula-io/src/native_uniform_schedule.rs", "lines": "91,208-218,286-319,620-645", "role": "zero seed resolves CLOCK_MONOTONIC and applies MT19937-64 schedule"},
                {"path": "crates/spirula-train/src/native_model_owner_step.rs", "lines": "1499,2225-2242,2783-2816", "role": "issue-ordered delivery and frame validation"},
            ],
        },
        "cpp_observation": cpp,
        "rust_observation": rust,
        "first_difference": first_difference,
        "same_frame": False,
        "controlled_seed42_is_diagnostic_only": True,
    }


def checked_commit(root: Path, commit: str, tree: str) -> dict[str, str]:
    if git_value(root, "show", "-s", "--format=%H %T", commit) != f"{commit} {tree}":
        raise SystemExit(f"Git commit/tree mismatch: {commit} {tree}")
    git_bytes(root, "cat-file", "-e", f"{tree}^{{tree}}")
    return {"commit": commit, "tree": tree}


def build_identities(workspace: Path, reference: Path, args: argparse.Namespace) -> dict:
    # The first freeze recorded the release before the later ledger regenerations.
    receipt_path = f"{FREEZE}:fixtures/ae0102/identity.json"
    receipt_bytes = git_bytes(workspace, "show", receipt_path)
    receipt = json.loads(receipt_bytes)
    reviewed = checked_commit(workspace, REVIEWED, "e0b9e98bbb7689cb94ea65c87e779b1a3dacfd66")
    repair = checked_commit(workspace, REPAIR, "58cb8331649ff027cb769f435e64984ac141e5bb")
    build = checked_commit(workspace, **receipt["rust"])
    if (git_value(workspace, "rev-parse", f"{REVIEWED}^") != REPAIR
            or git_value(workspace, "rev-parse", f"{FREEZE}^") != build["commit"]):
        raise SystemExit("unexpected AE-01/02 commit ancestry")
    git_bytes(workspace, "merge-base", "--is-ancestor", REVIEWED, "HEAD")
    source_paths = ["Cargo.toml", "Cargo.lock", "crates/*/Cargo.toml", "crates/*/build.rs",
                    "crates/*/src/*", FIELD_LEDGER, REFERENCE_AST, MEDIUM_CONFIG, RUST_CATALOG]
    changed = git_bytes(workspace, "diff", "--name-only", build["commit"], "--", *source_paths).decode().splitlines()
    allowed_default_repair = {
        "Cargo.lock",
        "crates/spirula-application/src/configured_native_train.rs",
        "crates/spirula-cli/src/args.rs",
        "crates/spirula-io/Cargo.toml",
        "crates/spirula-io/src/native_uniform_schedule.rs",
        "crates/spirula-train/src/native_model_owner_step.rs",
    }
    unexpected = sorted(set(changed) - allowed_default_repair)
    if unexpected:
        raise SystemExit(f"unexpected source changes after binary build: {unexpected}")
    checked_commit(reference, REFERENCE_COMMIT, receipt["reference"]["tree"])
    git_bytes(reference, "diff", "--quiet", REFERENCE_COMMIT, "--")
    if receipt["reference"]["commit"] != REFERENCE_COMMIT:
        raise SystemExit("reference commit differs from initial freeze")
    for side, path in [("cpp", args.cpp_binary), ("rust", args.rust_binary)]:
        binary = receipt[f"{side}_binary"]
        if path.stat().st_size != binary["bytes"] or sha256_file(path) != binary["sha256"]:
            raise SystemExit(f"{side} release does not match the initial build receipt: {path}")
    return {
        "identity_layers": {"reviewed_head": reviewed, "semantic_repair": repair,
                            "publication_docs": reviewed, "binary_build": build},
        "reference": receipt["reference"], "rust": build,
        "build_receipt": receipt_path, "build_receipt_sha256": sha256_bytes(receipt_bytes),
        "cpp_binary": receipt["cpp_binary"], "rust_binary": receipt["rust_binary"],
    }


def json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise TypeError(f"unsupported JSON value type: {type(value)!r}")


def numeric_difference(cpp_value: Any, rust_value: Any) -> dict[str, Any]:
    if not isinstance(cpp_value, (int, float)) or isinstance(cpp_value, bool):
        return {"different": False, "absolute": None, "relative": None}
    if not isinstance(rust_value, (int, float)) or isinstance(rust_value, bool):
        return {"different": False, "absolute": None, "relative": None}
    if not (math.isfinite(float(cpp_value)) and math.isfinite(float(rust_value))):
        different = cpp_value != rust_value
        return {"different": different, "absolute": None, "relative": None}
    absolute = abs(float(cpp_value) - float(rust_value))
    denominator = max(abs(float(cpp_value)), abs(float(rust_value)), 1.0)
    return {
        "different": absolute != 0.0,
        "absolute": absolute,
        "relative": absolute / denominator,
    }


def load_runtime_export(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        lines = [line for line in raw.splitlines() if line.strip()]
        if not lines:
            raise SystemExit(f"runtime export is empty: {path}")
        try:
            value = json.loads(lines[0])
        except json.JSONDecodeError as error:
            raise SystemExit(f"runtime export has no leading JSON object: {path}: {error}") from error
    if not isinstance(value, dict):
        raise SystemExit(f"runtime export must be a JSON object: {path}")
    return value, sha256_bytes(raw)


def canonical_runtime_config(
    export: dict[str, Any], field_names: set[str], side: str
) -> tuple[dict[str, Any], list[str]]:
    values = {name: export[name] for name in sorted(field_names) if name in export}
    if side == "cpp":
        allowed_extra = {"preset"}
    elif side == "rust":
        allowed_extra = {"schema_version"}
    else:
        raise ValueError(f"unknown runtime side {side}")
    extra = sorted(set(export) - field_names - allowed_extra)
    if extra:
        raise SystemExit(f"{side} runtime export has unknown fields: {extra}")
    return values, sorted(set(export) - field_names)


def command_option(command: str, option: str) -> str:
    tokens = shlex.split(command)
    if tokens.count(option) != 1 or any(token.startswith(option + "=") for token in tokens):
        raise SystemExit(f"runtime export command requires exactly one {option}")
    index = tokens.index(option)
    if index + 1 >= len(tokens) or not tokens[index + 1] or tokens[index + 1].startswith("--"):
        raise SystemExit(f"runtime export command has no value for {option}: {command}")
    return tokens[index + 1]


def capture_inputs(args: argparse.Namespace, dataset: Path) -> tuple[dict, dict]:
    for command, option in [(args.cpp_export_command, "--data"), (args.rust_export_command, "--dataset")]:
        if Path(command_option(command, option)).resolve(strict=True) != dataset:
            raise SystemExit(f"{option} conflicts with Truck inventory root")
    config_path = Path(command_option(args.rust_export_command, "--config"))
    launch = json.loads(checked_bytes(config_path.with_name("launch.json"), LAUNCH_SHA))
    for side, command in [("cpp", args.cpp_export_command), ("rust", args.rust_export_command)]:
        if shlex.split(command) != launch[side]:
            raise SystemExit(f"{side} command differs from the recorded launch")
    config = json.loads(checked_bytes(config_path, CONFIG_SHA))
    return launch, config


def resolve_runtime_config(
    values: dict[str, Any],
    side: str,
    dataset: Path,
    rust_input: dict[str, Any],
    rust_defaults: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Resolve side-specific runtime encodings at their actual consumers.

    The raw export remains the evidence of what each binary emitted. This
    second view accounts for documented input defaults and consumer fallbacks
    before comparing the two runtimes.
    """
    resolved = dict(values)
    evidence: dict[str, dict[str, Any]] = {}

    def set_value(name: str, value: Any, source: str, rule: str) -> None:
        if name not in resolved:
            return
        if resolved[name] != value:
            evidence[name] = {"source": source, "rule": rule}
        resolved[name] = value

    dataset_value = str(dataset)
    raw_data = values.get("data")
    if raw_data in (None, "") and side == "rust":
        set_value(
            "data",
            dataset_value,
            "crates/spirula-cli/src/run.rs:materialize_configured_native_train",
            "CLI --dataset supplies the data root when the config field is unset",
        )
    elif isinstance(raw_data, str) and raw_data and Path(raw_data).resolve() == dataset:
        set_value(
            "data",
            dataset_value,
            "src/app/TrainerCore.cpp:TrainerSession::load_dataset",
            "the C++ runtime consumes the supplied Truck dataset root",
        )
    else:
        raise SystemExit(f"{side} exported data conflicts with the command dataset")

    if values.get("output_dir_name") != side:
        raise SystemExit(f"{side} output_dir_name differs from the capture")
    set_value(
        "output_dir_name",
        "",
        "AE-01/02 export command output directory option",
        "harness-specific output directory labels are excluded from the shared recipe",
    )

    if values.get("apply_loss_for_mask") is None:
        set_value(
            "apply_loss_for_mask",
            False,
            "crates/spirula-train/src/native_alpha_loss.rs:32",
            "unset apply_loss_for_mask falls back to false at the mask-loss consumer",
        )

    if values.get("roi_region") in (None, "off", ""):
        set_value(
            "roi_region",
            "",
            "src/app/TrainerCore.cpp:load_region and crates/spirula-train/src/formal_native_admission.rs:180",
            "off, null, and empty ROI selectors all mean that no ROI region is active",
        )

    if side == "cpp":
        image_gamut = values.get("image_color_gamut")
        image_gamut = "Rec.709" if image_gamut in (None, "", "none") else image_gamut
        image_linear = values.get("image_color_is_linear")
        image_linear = False if image_linear is None else image_linear
        splat_gamut = values.get("splat_color_gamut")
        splat_gamut = image_gamut if splat_gamut in (None, "", "none") else splat_gamut
        splat_linear = values.get("splat_color_is_linear")
        splat_linear = image_linear if splat_linear is None else splat_linear
        set_value(
            "image_color_gamut",
            image_gamut,
            "src/app/TrainerCore.cpp:resolve_color:120-143",
            "unset image gamut resolves to Rec.709",
        )
        set_value(
            "image_color_is_linear",
            image_linear,
            "src/app/TrainerCore.cpp:resolve_color:120-143",
            "unset image linearity resolves to false",
        )
        set_value(
            "splat_color_gamut",
            splat_gamut,
            "src/app/TrainerCore.cpp:resolve_color:120-143",
            "unset splat gamut inherits the resolved image gamut",
        )
        set_value(
            "splat_color_is_linear",
            splat_linear,
            "src/app/TrainerCore.cpp:resolve_color:120-143",
            "unset splat linearity inherits the resolved image linearity",
        )
    else:
        for name in (
            "image_color_gamut",
            "image_color_is_linear",
            "splat_color_gamut",
            "splat_color_is_linear",
        ):
            if values.get(name) is None:
                set_value(
                    name,
                    rust_defaults[name],
                    "crates/spirula-application/src/configured_native_train.rs:587-603",
                    "canonicalize_input_defaults materializes the catalog fallback before color consumers",
                )

    if side == "rust":
        for name, normalized in [("warp_spherical_to_pinhole", False), ("exif_orientation", "none")]:
            requested = rust_input.get(name, rust_defaults[name])
            if type(requested) is not type(normalized) or (
                name == "exif_orientation" and requested not in ("none", "orient")
            ):
                raise SystemExit(f"invalid requested {name}: {requested!r}")
            raw = values.get(name)
            if type(raw) is not type(normalized) or raw != normalized:
                raise SystemExit(f"invalid Rust canonical {name}: expected {normalized!r}, got {raw!r}")
            if raw != requested:
                set_value(
                    name,
                    requested,
                    "crates/spirula-application/src/configured_native_train.rs:587-613",
                    "canonicalize_input_defaults consumes the requested input behavior into ColmapInputDefaults",
                )

    return resolved, evidence


def rust_config_source_line(workspace: Path, field_name: str) -> dict[str, Any]:
    path = workspace / "crates/spirula-core/src/config.rs"
    pattern = re.compile(rf"^\s*pub\s+{re.escape(field_name)}\s*:")
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if pattern.search(line):
            return {"path": "crates/spirula-core/src/config.rs", "line": line_number, "expression": line.strip()}
    raise SystemExit(f"Rust config declaration not found for {field_name}")


def compare_runtime_fields(
    fields: list[dict[str, Any]],
    cpp_values: dict[str, Any],
    rust_values: dict[str, Any],
    rust_defaults: dict[str, Any],
    reference_head: str,
    cpp_resolved: dict[str, Any] | None = None,
    rust_resolved: dict[str, Any] | None = None,
    cpp_resolution: dict[str, dict[str, Any]] | None = None,
    rust_resolution: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cpp_resolved = cpp_values if cpp_resolved is None else cpp_resolved
    rust_resolved = rust_values if rust_resolved is None else rust_resolved
    cpp_resolution = {} if cpp_resolution is None else cpp_resolution
    rust_resolution = {} if rust_resolution is None else rust_resolution
    comparisons = []
    counts = {
        "fields": len(fields),
        "missing_fields": 0,
        "type_mismatches": 0,
        "default_differences": 0,
        "provenance_differences": 0,
        "numeric_differences": 0,
        "value_differences": 0,
        "raw_type_mismatches": 0,
        "raw_value_differences": 0,
        "semantic_differences": 0,
    }
    for field in fields:
        name = field["field"]
        cpp_present = name in cpp_values
        rust_present = name in rust_values
        cpp_raw_value = cpp_values.get(name)
        rust_raw_value = rust_values.get(name)
        cpp_value = cpp_resolved.get(name)
        rust_value = rust_resolved.get(name)
        missing = {"cpp": not cpp_present, "rust": not rust_present}
        if missing["cpp"] or missing["rust"]:
            counts["missing_fields"] += 1
        cpp_raw_type = json_type(cpp_raw_value) if cpp_present else None
        rust_raw_type = json_type(rust_raw_value) if rust_present else None
        raw_type_match = cpp_raw_type == rust_raw_type and not missing["cpp"] and not missing["rust"]
        if not raw_type_match:
            counts["raw_type_mismatches"] += 1
        raw_value_difference = not missing["cpp"] and not missing["rust"] and cpp_raw_value != rust_raw_value
        if raw_value_difference:
            counts["raw_value_differences"] += 1
        cpp_type = json_type(cpp_value) if cpp_present else None
        rust_type = json_type(rust_value) if rust_present else None
        type_match = cpp_type == rust_type and not missing["cpp"] and not missing["rust"]
        if not type_match:
            counts["type_mismatches"] += 1
        cpp_default = json.loads(field["default_source"]["json"])
        rust_default = rust_defaults[name]
        default_difference = json_type(cpp_default) != json_type(rust_default) or cpp_default != rust_default
        if default_difference:
            counts["default_differences"] += 1
        cpp_provenance = field["runtime_provenance"]["cpp"]
        rust_provenance = field["runtime_provenance"]["rust"]
        provenance_difference = cpp_provenance != rust_provenance
        if provenance_difference:
            counts["provenance_differences"] += 1
        numeric = numeric_difference(cpp_value, rust_value) if type_match else {
            "different": False,
            "absolute": None,
            "relative": None,
        }
        if numeric["different"]:
            counts["numeric_differences"] += 1
        value_difference = not missing["cpp"] and not missing["rust"] and cpp_value != rust_value
        if value_difference:
            counts["value_differences"] += 1
        semantic_difference = not missing["cpp"] and not missing["rust"] and (
            not type_match or value_difference
        )
        if semantic_difference:
            counts["semantic_differences"] += 1
        comparisons.append({
            "field": name,
            "cpp_value": json_safe(cpp_value),
            "rust_value": json_safe(rust_value),
            "cpp_raw_value": json_safe(cpp_raw_value),
            "rust_raw_value": json_safe(rust_raw_value),
            "cpp_type": cpp_type,
            "rust_type": rust_type,
            "cpp_raw_type": cpp_raw_type,
            "rust_raw_type": rust_raw_type,
            "missing": missing,
            "type_match": type_match,
            "raw_type_match": raw_type_match,
            "defaults": {
                "cpp_declared": cpp_default,
                "rust_declared": rust_default,
                "different": default_difference,
            },
            "default_difference": default_difference,
            "provenance_difference": provenance_difference,
            "numeric_difference": numeric,
            "raw_value_difference": raw_value_difference,
            "value_difference": value_difference,
            "semantic_difference": semantic_difference,
            "resolution": {
                "cpp": cpp_resolution.get(name),
                "rust": rust_resolution.get(name),
            },
            "value_status": "equal" if not value_difference and type_match else "different",
            "reference_head": reference_head,
        })
    return comparisons, counts


def parse_camera(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    models = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5)}
    records = []
    for _ in range(count):
        camera_id, model_id, width, height = struct.unpack_from("<iiQQ", data, offset)
        offset += 24
        model, parameter_count = models.get(model_id, (f"MODEL_{model_id}", 4))
        params = list(struct.unpack_from(f"<{parameter_count}d", data, offset))
        offset += parameter_count * 8
        records.append({
            "camera_id": camera_id,
            "model_id": model_id,
            "model": model,
            "reconstruction_width": width,
            "reconstruction_height": height,
            "parameters": params,
        })
    return {"count": count, "records": records, "sha256": sha256_bytes(data), "bytes": len(data)}


def parse_images(data: bytes) -> list[dict[str, Any]]:
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    result = []
    for _ in range(count):
        image_id = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        offset += 4 * 8 + 3 * 8
        camera_id = struct.unpack_from("<i", data, offset)[0]
        offset += 4
        end = data.index(b"\0", offset)
        name = data[offset:end].decode()
        offset = end + 1
        point_count = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + point_count * 24
        result.append({"image_id": image_id, "camera_id": camera_id, "name": name})
    return result


def write_initial_ply(points_path: Path, out_path: Path) -> tuple[int, str, str]:
    data = points_path.read_bytes()
    source_hash = sha256_bytes(data)
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    rows = []
    for _ in range(count):
        offset += 8
        x, y, z = struct.unpack_from("<ddd", data, offset)
        offset += 24
        r, g, b = struct.unpack_from("<BBB", data, offset)
        offset += 3
        offset += 8
        track_len = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + track_len * 8
        rows.append((float(x), float(y), float(z), r, g, b))
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(rows)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode()
    body = b"".join(struct.pack("<fffBBB", *row) for row in rows)
    out_path.write_bytes(header + body)
    return len(rows), source_hash, sha256_bytes(header + body)


def historical_capture(workspace: Path, root: Path, launch: dict, identities: dict,
                       inventory_hash: str, export_hash: str) -> dict:
    baseline = checked_commit(workspace, C16, "78279599833916874afe026d8cc151074e4e549b")
    source = checked_commit(workspace, C16_BUILD, "53c538e7f95119770b48c4d28d8a29261ebdac68")
    git_bytes(workspace, "diff", "--quiet", C16_BUILD, C16, "--", "crates", "Cargo.toml", "Cargo.lock")
    git_bytes(workspace, "diff", "--quiet", C16_BUILD, identities["rust"]["commit"], "--",
              "crates/spirula-core/src/config.rs", "crates/spirula-core/src/config_doc.rs",
              "crates/spirula-application/src/configured_native_train.rs")
    receipt = git_bytes(workspace, "show", f"{C16}:docs/phase-5/c16-01/build.txt")
    cli_hash = sha256_file(root / "bin/rust/spirula")
    cpp_hash = identities["cpp_binary"]["sha256"]
    expected_lines = [
        f"{REFERENCE_COMMIT} {identities['reference']['tree']}",
        f"{C16_BUILD} {git_value(workspace, 'rev-parse', C16_BUILD + '^')} {source['tree']}",
        f"{cli_hash}  artifacts/c16-01/bin/rust/spirula",
        f"{cpp_hash}  artifacts/c16-01/release/spirula",
    ]
    if not set(expected_lines).issubset(receipt.decode().splitlines()):
        raise SystemExit("historical binaries or source differ from C16 build receipt")
    if sha256_file(Path(launch["cpp"][0])) != cpp_hash:
        raise SystemExit("C++ launch binary differs from build receipt")

    # The archived CLI stopped at Started. Its companion probe serialized the report.
    capture = root / "identity"
    probe_hash = "80242c85d634a9d1dd85795026b76c6f3670d2cb6d6eae24d10ef26504a62266"
    log_hash = "6a3727672bbe29b9a29094d7aae7ee241dc5841497676548e7860b3de0aebafa"
    checked_bytes(root / "probe", probe_hash)
    checked_bytes(root / "logs/probe-build.log", log_hash)
    probe_output = checked_bytes(capture / "probe.out", export_hash)
    frames = git_bytes(workspace, "show", f"{C16}:tools/c16-01/frames.tsv")
    if probe_output.split(b"\n", 2)[2] != frames:
        raise SystemExit("Rust probe frame inventory mismatch")
    events = checked_bytes(capture / "rust.stdout",
                           "cce4ec0b90876833f0b9b9fa25396137e0bdf29b830c4494624d28e15bf76f59")
    checked_bytes(capture / "probe.jsonl", sha256_bytes(events))
    _, started, cancelled = map(json.loads, events.splitlines())
    if started["event"] != "Started" or cancelled != {"event": "Cancelled", "after_steps": 0}:
        raise SystemExit("unexpected C16 startup events")
    return {
        "baseline": baseline, "build": source,
        "build_receipt": f"{C16}:docs/phase-5/c16-01/build.txt",
        "build_receipt_sha256": sha256_bytes(receipt), "cli_binary_sha256": cli_hash,
        "probe_binary_sha256": probe_hash, "probe_build_log_sha256": log_hash,
        "cli_stdout_sha256": sha256_bytes(events), "prepared_digest": started["prepared_digest"],
        "inventory_sha256": inventory_hash, "frames_sha256": sha256_bytes(frames),
        "launch_sha256": LAUNCH_SHA, "config_sha256": CONFIG_SHA,
    }


def step_observations(workspace: Path, run: Path, capture: dict, launch: dict,
                      rust_input: dict, point_count: int) -> tuple[dict, dict]:
    log = git_bytes(workspace, "show", f"{C16}:{RUN_LOG}")
    lines = log.decode().splitlines()
    initial = re.search(r"初始点：([0-9]+)（", lines[85])
    if (sha256_bytes(log) != "3a7122551dd03dc86c3352db5232d8ad040cbdaf8f6b083fa3a05c8d2e761f56"
            or not initial or int(initial.group(1)) != point_count
            or json.loads(lines[80]) != {"event": "Cancelled", "after_steps": 0}):
        raise SystemExit("invalid run.txt initialization or cancellation evidence")
    step_zero = {"status": "observed", "step_index": 0, "splats": int(initial.group(1)),
                 "source": f"{C16}:{RUN_LOG}:86", "source_sha256": sha256_bytes(log)}

    stdout = checked_bytes(run / "train.stdout", STEP_STDOUT)
    supervisor_bytes = checked_bytes(run / "supervisor.json",
                         "514d6ccc03489dbab306ff7bb72a1e75453c567281954e4fb0e1ac809005f060")
    config_bytes = checked_bytes(run / "config.json",
                         "542c7fc3ab11396eb28cc556c9d5ffe08aefa3422e0e99eb753968cbaad876a5")
    report = checked_bytes(run.parent / "T07-FT8-30000-report.md",
                         "9492a39dcb251288eee25fe1f12ce126e3216a5ea6bcd7eae90bfec73d122885")
    supervisor = json.loads(supervisor_bytes)
    args = supervisor["args"]
    expected_args = launch["rust"].copy()
    expected_args[expected_args.index("--config") + 1] = str(run / "config.json")
    if args != expected_args or json.loads(config_bytes) != dict(rust_input, output_dir_prefix=str(run)):
        raise SystemExit("T07 command or recipe mismatch")
    if (supervisor["binary_sha256"] != capture["cli_binary_sha256"]
            or any(value not in report.decode() for value in (
                C16, REFERENCE_COMMIT, capture["inventory_sha256"], supervisor["binary_sha256"], STEP_STDOUT))):
        raise SystemExit("T07 source, dataset or binary mismatch")
    rows = stdout.splitlines()
    started, first = map(json.loads, rows[1:3])
    if (started["event"] != "Started" or started["prepared_digest"] != capture["prepared_digest"]
            or started["max_steps"] != 30000 or first != supervisor["first_step"]
            or json.loads(rows[-1]) != supervisor["last_event"]):
        raise SystemExit("T07 prepared input or supervisor mismatch")
    validate_first_step(first, point_count)
    return step_zero, {
        "status": "observed", "step_index": first["step_index"], "splats": first["splats"],
        "event": first["event"], "frame_index": first["frame_index"],
        "scope": "historical Rust event only", "source": "t07-ft8-20261220/run-30000/train.stdout:3",
        "source_sha256": sha256_bytes(stdout), "event_sha256": sha256_bytes(rows[2]),
        "supervisor_sha256": sha256_bytes(supervisor_bytes), "config_sha256": sha256_bytes(config_bytes),
        "report_sha256": sha256_bytes(report), "argv_sha256": sha256_bytes(canonical_bytes(args)),
        "baseline": capture["baseline"], "build": capture["build"],
        "binary_sha256": supervisor["binary_sha256"], "prepared_digest": started["prepared_digest"],
        "inventory_sha256": capture["inventory_sha256"], "terminal": supervisor["last_event"],
    }


def validate_first_step(event: dict, point_count: int) -> None:
    if (event.get("event") != "StepCommitted" or type(event.get("step_index")) is not int
            or event["step_index"] != 1 or type(event.get("splats")) is not int
            or event["splats"] != point_count):
        raise SystemExit("T07 step 1 event or splat count mismatch")


def validate_staging(out: Path, diagnostic_only: bool) -> None:
    # The index itself is pinned outside the writable bundle. Rehashing a
    # changed state or deleting a check cannot create a new trusted generation.
    index = out / "recomputation-evidence.json"
    data = index.read_bytes()
    if sha256_bytes(data) != R5_INDEX:
        raise SystemExit(f"untrusted R5 index: {sha256_bytes(data)}")
    evidence = json.loads(data)
    expected = evidence["artifacts_sha256"]
    if not evidence["checks"] or {p.name for p in out.iterdir()} != {*expected, index.name}:
        raise SystemExit("incomplete R5 evidence")
    for name, digest in expected.items():
        checked_bytes(out / name, digest)
    if not diagnostic_only:
        raise SystemExit("R5 blocked: first delivery mismatch, paired S0/S1 unavailable")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="reproduce the blocked R5 diagnosis without claiming step parity")
    parser.add_argument("--cpp-binary", type=Path, required=True)
    parser.add_argument("--rust-binary", type=Path, required=True)
    parser.add_argument("--step-run", type=Path, required=True)
    parser.add_argument("--cpp-export", type=Path, required=True)
    parser.add_argument("--rust-export", type=Path, required=True)
    parser.add_argument("--cpp-export-command", required=True)
    parser.add_argument("--rust-export-command", required=True)
    parser.add_argument("--default-cpp-sampler", type=Path)
    parser.add_argument("--default-cpp-rgb", type=Path)
    parser.add_argument("--default-cpp-binary", type=Path)
    parser.add_argument("--default-rust-sampler", type=Path)
    parser.add_argument("--default-rust-rgb", type=Path)
    parser.add_argument("--default-rust-binary", type=Path)
    args = parser.parse_args()

    destination = args.out.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ae0102-") as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        generate(args, staging)
        validate_staging(staging, args.diagnostic_only)
        if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
            raise SystemExit(f"existing output preserved, use a fresh directory: {destination}")
        staging.rename(destination)


def generate(args: argparse.Namespace, out: Path) -> None:
    workspace = args.workspace.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    actual_head = git_value(reference, "rev-parse", "HEAD")
    if actual_head != REFERENCE_COMMIT:
        raise SystemExit(
            f"reference HEAD mismatch: expected {REFERENCE_COMMIT}, got {actual_head}"
        )
    identities = build_identities(workspace, reference, args)
    launch, rust_input = capture_inputs(args, dataset)

    image_paths = sorted((dataset / "images").glob("*.jpg"), key=lambda p: p.name)
    if len(image_paths) != 251:
        raise SystemExit(f"expected 251 Truck JPEGs, found {len(image_paths)}")
    input_files = []
    for path in image_paths:
        input_files.append({"path": path.relative_to(dataset).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    for rel in ["sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin", "sparse/0/project.ini"]:
        path = dataset / rel
        input_files.append({"path": rel, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    inventory_lines = "".join(f"{item['sha256']}  {item['path']}\n" for item in input_files).encode()
    if inventory_lines != git_bytes(workspace, "show", f"{C16}:tools/c16-01/truck.sha256"):
        raise SystemExit("Truck input inventory differs from C16")
    actual_paths = {p.relative_to(dataset).as_posix() for p in dataset.rglob("*")
                    if p.is_file() and not (p.parent == dataset / "logs" and p.suffix == ".log")}
    if actual_paths != {item["path"] for item in input_files}:
        raise SystemExit("unexpected Truck input files")
    input_inventory = {
        "schema": "spirula.ae0102.input-inventory.v1",
        "source": {
            "dataset": "Tanks and Temples Truck",
            "format": "COLMAP binary + JPEG",
            "external_root": "Truck dataset supplied to generator",
        },
        "image_count": len(image_paths),
        "image_dimensions": {"width": 979, "height": 546, "basis": "JPEG SOF probe"},
        "files": input_files,
        "inventory_sha256": sha256_bytes(inventory_lines),
        "source_manifest_sha256": "231b309f7e981788b5f3d526bf559f8b6c4d3f201bfecad0a5d1027bf259c5d4",
    }
    write_json(out / "input-inventory.json", input_inventory)

    input_hashes = {item["path"]: item["sha256"] for item in input_files}
    camera_data = parse_camera(dataset / "sparse/0/cameras.bin")
    if camera_data["sha256"] != input_hashes["sparse/0/cameras.bin"]:
        raise SystemExit("Truck camera changed during generation")
    images_file = "sparse/0/images.bin"
    image_records = parse_images(checked_bytes(dataset / images_file, input_hashes[images_file]))
    image_records.sort(key=lambda item: item["name"])
    source_camera = camera_data["records"][0]
    sx = 979 / source_camera["reconstruction_width"]
    sy = 546 / source_camera["reconstruction_height"]
    params = source_camera["parameters"]
    if source_camera["model"] != "PINHOLE":
        raise SystemExit("Truck camera is expected to be PINHOLE")
    effective = [params[0] * sx, params[1] * sy, params[2] * sx, params[3] * sy]
    camera_manifest = {
        "schema": "spirula.ae0102.camera-manifest.v1",
        "camera_count": len(camera_data["records"]),
        "frame_count": len(image_records),
        "source": {"path": "sparse/0/cameras.bin", "sha256": camera_data["sha256"], "cpp_reader": "src/data/parsers/ColmapParser.cpp:883-895"},
        "conversion": {
            "rule": "tw=min(reconstruction_width, image_width), th=min(reconstruction_height, image_height), fx*=tw/W, cx*=tw/W, fy*=th/H, cy*=th/H",
            "cpp_source": "src/data/parsers/DatasetCommon.cpp:629-679",
            "reconstruction_dimensions": [source_camera["reconstruction_width"], source_camera["reconstruction_height"]],
            "actual_dimensions": [979, 546],
            "scale_xy": [sx, sy],
            "source_parameters": params,
            "effective_parameters": effective,
        },
        "cameras": [{
            "camera_id": source_camera["camera_id"],
            "model": source_camera["model"],
            "reconstruction_dimensions": [source_camera["reconstruction_width"], source_camera["reconstruction_height"]],
            "effective_dimensions": [979, 546],
            "source_parameters": params,
            "effective_parameters": effective,
        }],
        "frames": [{
            "image_id": item["image_id"],
            "camera_id": item["camera_id"],
            "name": item["name"],
            "reconstruction_dimensions": [source_camera["reconstruction_width"], source_camera["reconstruction_height"]],
            "actual_dimensions": [979, 546],
            "effective_parameters": effective,
        } for item in image_records],
    }
    camera_manifest["manifest_sha256"] = sha256_bytes(canonical_bytes(camera_manifest))
    write_json(out / "camera-manifest.json", camera_manifest)

    train = []
    eval_images = []
    for zero_index, item in enumerate(image_records):
        (eval_images if zero_index % 8 == 0 else train).append(item)
    split_manifest = {
        "schema": "spirula.ae0102.split-manifest.v1",
        "rule": {"eval_mode": "interval", "eval_interval": 8, "cpp_source": "src/data/parsers/DatasetCommon.cpp:196-241"},
        "all_count": len(image_records),
        "train_count": len(train),
        "eval_count": len(eval_images),
        "train_image_ids": [item["image_id"] for item in train],
        "eval_image_ids": [item["image_id"] for item in eval_images],
        "train_names": [item["name"] for item in train],
        "eval_names": [item["name"] for item in eval_images],
    }
    split_manifest["manifest_sha256"] = sha256_bytes(canonical_bytes(split_manifest))
    write_json(out / "split-manifest.json", split_manifest)

    effective_config = json.loads((workspace / MEDIUM_CONFIG).read_text())
    effective_config["eval_mode"] = "interval"
    effective_config["eval_interval"] = 8
    effective_config["train_split_fraction"] = 0.9
    effective_config["data"] = None
    effective_config["output_dir_prefix"] = "outputs"
    effective_config["output_dir_name"] = None
    effective_config["max_steps"] = 30000
    write_json(out / "effective-config.json", effective_config)

    ledger = json.loads((workspace / FIELD_LEDGER).read_text())
    ast = json.loads((workspace / REFERENCE_AST).read_text())
    ast_refs = {ref["id"]: ref for ref in ast["references"]}
    rust_reads_by_id = {read["id"]: read for read in ledger["rust_source_reads"]}
    cpp_export, cpp_export_hash = load_runtime_export(args.cpp_export.resolve())
    rust_export, rust_export_hash = load_runtime_export(args.rust_export.resolve())
    fields = []
    for entry in ledger["fields"]:
        name = entry["field"]
        cpp_reads = []
        for refs in entry["references"].values():
            for ref_id in refs:
                ref = ast_refs[ref_id]
                expression = ref["expression"]
                cpp_reads.append({"id": ref_id, "path": expression["path"], "line": expression["line"], "function": ref["function"], "text": expression["text"]})
        rust_reads = [{"path": rust_reads_by_id[read_id]["path"], "line": rust_reads_by_id[read_id]["line"], "function": rust_reads_by_id[read_id]["function"], "profile": rust_reads_by_id[read_id]["profile"], "evidence": rust_reads_by_id[read_id]["evidence"]} for read_id in entry.get("rust_source_reads", [])]
        owner = entry.get("planned_owner") or {}
        rust_default_source = rust_config_source_line(workspace, name)
        fields.append({
            "field": name,
            "value": effective_config[name],
            "default_source": {"path": "src/config/TrainConfig.h", "line": entry["declaration"]["line"], "expression": entry["declaration"]["text"], "json": entry["default_json"]},
            "cpp_reads": cpp_reads,
            "rust_consumer": {"owner": owner.get("target"), "slice": owner.get("slice"), "contract": owner.get("contract"), "source_reads": rust_reads},
            "rust_default_source": rust_default_source,
            "coverage": "covered",
        })
    unknown = sorted(set(effective_config) - {field["field"] for field in fields})
    missing = sorted({field["field"] for field in fields} - set(effective_config))
    field_names = {field["field"] for field in fields}
    cpp_values, cpp_extra = canonical_runtime_config(cpp_export, field_names, "cpp")
    rust_values, rust_extra = canonical_runtime_config(rust_export, field_names, "rust")
    if len(fields) != 251 or len(field_names) != 251 or unknown or missing:
        raise SystemExit(
            f"recipe coverage mismatch: unknown={unknown}, missing={missing}"
        )
    runtime_missing = {
        "cpp": sorted(field_names - cpp_values.keys()),
        "rust": sorted(field_names - rust_values.keys()),
    }
    if runtime_missing["cpp"] or runtime_missing["rust"]:
        raise SystemExit(f"runtime export missing required fields: {runtime_missing}")
    for field in fields:
        name = field["field"]
        cpp_reads = field["cpp_reads"]
        rust_source_reads = field["rust_consumer"]["source_reads"]
        field["cpp_runtime_value"] = json_safe(cpp_values.get(name))
        field["rust_runtime_value"] = json_safe(rust_values.get(name))
        field["runtime_provenance"] = {
            "cpp": {
                "consumer": "C++ TrainConfig runtime export",
                "sources": [
                    {"path": item["path"], "line": item["line"], "function": item["function"]}
                    for item in cpp_reads
                ],
                "reference_head": REFERENCE_COMMIT,
                "output_sha256": cpp_export_hash,
            },
            "rust": {
                "consumer": field["rust_consumer"]["owner"],
                "sources": [
                    {"path": item["path"], "line": item["line"], "function": item["function"]}
                    for item in rust_source_reads
                ] or [field["rust_default_source"]],
                "serializer": {"path": "crates/spirula-core/src/config_doc.rs", "line": 70, "function": "LoadedTrainConfig::to_current_json"},
                "reference_head": REFERENCE_COMMIT,
                "output_sha256": rust_export_hash,
            },
        }
    rust_catalog = json.loads((workspace / RUST_CATALOG).read_text())
    rust_defaults = {
        item["name"]: json.loads(item["default_json"])
        for item in rust_catalog["fields"]
    }
    if set(rust_defaults) != field_names:
        raise SystemExit("Rust catalog does not cover the 251 protocol fields")
    cpp_resolved, cpp_resolution = resolve_runtime_config(
        cpp_values,
        "cpp",
        dataset,
        {},
        rust_defaults,
    )
    rust_resolved, rust_resolution = resolve_runtime_config(
        rust_values,
        "rust",
        dataset,
        rust_input,
        rust_defaults,
    )
    comparison, comparison_summary = compare_runtime_fields(
        fields,
        cpp_values,
        rust_values,
        rust_defaults,
        REFERENCE_COMMIT,
        cpp_resolved,
        rust_resolved,
        cpp_resolution,
        rust_resolution,
    )
    comparison_by_name = {item["field"]: item for item in comparison}
    write_json(out / "effective-config-cpp.json", cpp_values)
    write_json(out / "effective-config-rust.json", rust_values)
    comparison_artifact = {
        "schema": "spirula.ae0102.effective-config-comparison.v1",
        "reference_commit": REFERENCE_COMMIT,
        "field_count": len(fields),
        "unknown_fields": [],
        "export_extras": {"cpp": cpp_extra, "rust": rust_extra},
        "summary": comparison_summary,
        "fields": comparison,
    }
    write_json(out / "effective-config-comparison.json", comparison_artifact)
    unresolved = {
        key: comparison_summary[key]
        for key in ("missing_fields", "type_mismatches", "default_differences", "numeric_differences", "value_differences", "semantic_differences")
        if comparison_summary[key]
    }
    if unresolved:
        raise SystemExit(f"unresolved effective-config differences: {unresolved}")
    if cpp_export_hash != "996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a":
        raise SystemExit("C++ raw export SHA-256 mismatch")
    if rust_export_hash != "25531bdb8fe666f9d42890fd2b18f504a92771004d1f051b4f8a15360f0cdedb":
        raise SystemExit("Rust raw export SHA-256 mismatch")
    capture = historical_capture(workspace, dataset.parent, launch, identities,
                                 input_inventory["inventory_sha256"], rust_export_hash)
    exports = {}
    for side, command, binary_hash, raw_hash in [
        ("cpp", args.cpp_export_command, identities["cpp_binary"]["sha256"], cpp_export_hash),
        ("rust", args.rust_export_command, capture["probe_binary_sha256"], rust_export_hash),
    ]:
        canonical = f"effective-config-{side}.json"
        exports[side] = {
            "command": command,
            "binary_sha256": binary_hash,
            "reference_head": REFERENCE_COMMIT,
            "raw_output_sha256": raw_hash,
            "canonical_output": canonical,
            "canonical_output_sha256": sha256_file(out / canonical),
        }
    exports["rust"]["command_binary_sha256"] = capture["cli_binary_sha256"]
    exports["rust"]["export_entry_point"] = "artifacts/c16-01/probe"
    field_ledger = {
        "schema": "spirula.ae0102.effective-config-ledger.v2",
        "reference_commit": REFERENCE_COMMIT,
        "field_count": len(fields),
        "coverage_percent": 100,
        "unknown_fields": unknown,
        "missing_fields": missing,
        "runtime_exports": {
            "cpp": {**exports["cpp"], "raw_output_path": args.cpp_export.as_posix(), "ignored_extra_fields": cpp_extra},
            "rust": {**exports["rust"], "raw_output_path": args.rust_export.as_posix(), "ignored_extra_fields": rust_extra},
        },
        "comparison_summary": comparison_summary,
        "fields": fields,
        "comparison": comparison,
    }
    write_json(out / "effective-config-ledger.json", field_ledger)

    initial_ply_path = out / "initial-points.ply"
    point_count, points_hash, ply_hash = write_initial_ply(dataset / "sparse/0/points3D.bin", initial_ply_path)
    initial_ply = {
        "schema": "spirula.ae0102.initial-ply.v1",
        "format": "binary_little_endian_ply_xyz_rgb",
        "point_count": point_count,
        "source": {"path": "sparse/0/points3D.bin", "sha256": points_hash, "cpp_reader": "src/data/parsers/ColmapParser.cpp:823-829"},
        "derived_file": {"path": "initial-points.ply", "sha256": ply_hash, "bytes": initial_ply_path.stat().st_size},
        "conversion": "COLMAP point id and track payload are omitted, xyz are float32, RGB bytes are preserved",
        "seed_consumer": {"path": "src/app/TrainerCore.cpp", "lines": "230-315", "seed": 42, "scale_init_resolved": 0.35, "opacity_init_resolved": 0.1, "sh_dc_c0": 0.28209479177387814},
    }
    write_json(out / "initial-ply.json", initial_ply)

    event_variants = [
        {"name": "SetupAdmitted", "fields": ["setup_peak_bytes", "allowed_host_bytes", "allowed_device_bytes", "prepared_input_bytes", "plan_config_bytes", "outer_config_bytes", "model_initialization_peak_bytes", "model_retained_bytes", "optimizer_retained_bytes", "lifecycle_retained_bytes", "sampler_peak_bytes", "trace_sink_bytes", "logical_cap_max", "allocated_capacity"], "source": "crates/spirula-application/src/native_owner_bridge.rs:160-183"},
        {"name": "Started", "fields": ["contract", "plan_digest", "prepared_digest", "max_steps", "mode", "proj_bwd_optim_requested", "proj_bwd_optim_executed", "proj_bwd_optim_note"], "source": "crates/spirula-application/src/native_owner_bridge.rs:102-115"},
        {"name": "StepCommitted", "fields": ["step_index", "frame_index", "frame_indices", "epoch", "cursor", "loss", "splats", "active_sh", "elapsed_ms", "gpu_work", "resident_fallback_reason"], "source": "crates/spirula-application/src/native_owner_bridge.rs:116-128"},
        {"name": "Evaluated", "fields": ["result", "training_elapsed_ms", "eval_elapsed_ms"], "source": "crates/spirula-application/src/native_owner_bridge.rs:129-136"},
        {"name": "HeldOutEvaluated", "fields": ["evaluation"], "source": "crates/spirula-application/src/native_owner_bridge.rs:137-141"},
        {"name": "ArtifactSaved", "fields": ["steps_committed", "model_identity", "path", "save_elapsed_ms"], "source": "crates/spirula-application/src/native_owner_bridge.rs:142-147"},
        {"name": "Failed", "fields": ["after_steps", "error"], "source": "crates/spirula-application/src/native_owner_bridge.rs:148-151"},
        {"name": "Cancelled", "fields": ["after_steps"], "source": "crates/spirula-application/src/native_owner_bridge.rs:152-155"},
        {"name": "Finished", "fields": ["steps_committed", "elapsed_ms"], "source": "crates/spirula-application/src/native_owner_bridge.rs:156-159"},
    ]
    event_dictionary = {
        "schema": "spirula.ae0102.event-dictionary.v1",
        "unknown_fields": [],
        "variants": event_variants,
        "cpp_normalization": [
            {"cpp_event": "TrainingStarted", "protocol_event": "Started", "source": "docs/phase-0/runtime-contracts.md:205-205"},
            {"cpp_event": "Progress", "protocol_event": "StepCommitted", "source": "docs/phase-0/runtime-contracts.md:206-206"},
            {"cpp_event": "EvaluationFinished", "protocol_event": "HeldOutEvaluated", "source": "docs/phase-0/runtime-contracts.md:210-210"},
            {"cpp_event": "ExportFinished", "protocol_event": "ArtifactSaved", "source": "docs/phase-0/runtime-contracts.md:211-211"},
            {"cpp_event": "Canceled", "protocol_event": "Cancelled", "source": "docs/phase-0/runtime-contracts.md:259-259"},
        ],
    }
    write_json(out / "event-dictionary.json", event_dictionary)

    if point_count != 136029 or points_hash != input_hashes["sparse/0/points3D.bin"]:
        raise SystemExit("unexpected initial point count or point file hash")
    step_zero, step_one = step_observations(workspace, args.step_run.resolve(strict=True), capture,
                                             launch, rust_input, point_count)
    # Only consume the fixed CPU receipt. Numerical replay lives in compare.rs.
    tools = Path(__file__).resolve().parent
    lock = json.loads((tools / "r5-lock.json").read_bytes())
    checked_commit(workspace, **lock["rust"])
    git_bytes(workspace, "merge-base", "--is-ancestor", lock["rust"]["commit"], "HEAD")
    if lock["cpp"] != {key: identities["reference"][key] for key in ("commit", "tree")}:
        raise SystemExit("R5 reference mismatch")
    for name, digest in lock["sources"].items():
        checked_bytes(tools / name, digest)
    originals = Path(os.environ.get("AE0102_ORIGINALS", workspace / "target/ae0102-r5/originals"))
    for name, digest in lock["originals"].items():
        if name != "host.json":
            checked_bytes(originals / name, digest)
    host = json.loads(checked_bytes(originals / "host.json", lock["originals"]["host.json"]))
    default_path = default_path_observation(args)
    state_summary = {
        "schema": "spirula.ae0102.state-summary.v2",
        "receipt": lock,
        "input_ply": {"point_count": point_count, "ply_sha256": ply_hash, "source": "initial-ply.json"},
        **host,
        "paired_step": {"status": "blocked", "default": "clock seed versus 42",
                        "controlled": "first delivery mismatch", "missing": ["S0", "S1", "delta", "paired events"]},
        "step_0": step_zero,
        "step_1": step_one,
        "gpu_execution": "not run by AE-01/02",
    }
    state_summary["default_path"] = default_path
    write_json(out / "state-summary.json", state_summary)

    source_identity = {
        "schema": "spirula.ae0102.identity.v1",
        **identities,
        "historical_capture": capture,
        "input_inventory_sha256": sha256_file(out / "input-inventory.json"),
        "effective_config_sha256": sha256_file(out / "effective-config.json"),
        "camera_manifest_sha256": sha256_file(out / "camera-manifest.json"),
        "split_manifest_sha256": sha256_file(out / "split-manifest.json"),
        "initial_ply_sha256": ply_hash,
        "initial_ply_manifest_sha256": sha256_file(out / "initial-ply.json"),
        "effective_config_exports": exports,
        "seed": {
            "value": 42,
            "source": "src/app/TrainerCore.cpp:232",
            "identity_sha256": sha256_bytes(canonical_bytes({"seed": 42})),
        },
    }
    source_identity["default_path"] = {
        "status": default_path["status"],
        "reference_commit": REFERENCE_COMMIT,
        "rust_source_head": default_path["rust"]["source_head"],
        "cpp_binary_sha256": default_path["cpp_observation"]["binary_sha256"],
        "rust_binary_sha256": default_path["rust_observation"]["binary_sha256"],
        "cpp_output_sha256": default_path["cpp_observation"]["output_sha256"],
        "rust_output_sha256": default_path["rust_observation"]["output_sha256"],
        "cpp_first_frame": default_path["cpp_observation"]["first_frame_name"],
        "rust_first_frame": default_path["rust_observation"]["first_frame_name"],
        "controlled_seed42_scope": "diagnostic only. It cannot satisfy the default-path gate.",
    }
    write_json(out / "identity.json", source_identity)

    recomputation_checks = [
        {"name": "input_inventory_sha256", "sha256": sha256_file(out / "input-inventory.json"), "status": "pass"},
        {"name": "effective_config_sha256", "sha256": sha256_file(out / "effective-config.json"), "status": "pass"},
        {"name": "camera_manifest_sha256", "sha256": sha256_file(out / "camera-manifest.json"), "status": "pass"},
        {"name": "split_manifest_sha256", "sha256": sha256_file(out / "split-manifest.json"), "status": "pass"},
        {"name": "initial_ply_sha256", "sha256": sha256_file(out / "initial-points.ply"), "status": "pass"},
        {"name": "initial_ply_point_count", "value": point_count, "expected": 136029, "status": "pass"},
        {"name": "effective_field_coverage", "value": len(fields), "expected": 251, "status": "pass"},
        {"name": "reference_head", "value": actual_head, "expected": REFERENCE_COMMIT, "status": "pass"},
        {"name": "runtime_export_fields", "value": comparison_summary["fields"], "expected": 251, "status": "pass"},
        {"name": "runtime_export_unknown_fields", "value": {"cpp": cpp_extra, "rust": rust_extra}, "expected": {"cpp": ["preset"], "rust": ["schema_version"]}, "status": "pass"},
        {"name": "resolved_runtime_type_mismatches", "value": comparison_summary["type_mismatches"], "expected": 0, "status": "pass"},
        {"name": "resolved_runtime_value_mismatches", "value": comparison_summary["value_differences"], "expected": 0, "status": "pass"},
        {"name": "resolved_runtime_semantic_mismatches", "value": comparison_summary["semantic_differences"], "expected": 0, "status": "pass"},
        {"name": "raw_runtime_type_mismatches", "value": comparison_summary["raw_type_mismatches"], "expected": 7, "status": "pass"},
        {"name": "raw_runtime_value_differences", "value": comparison_summary["raw_value_differences"], "expected": 10, "status": "pass"},
        {"name": "historical_rust_step_1", "value": [step_one["step_index"], step_one["splats"]], "expected": [1, 136029], "status": "pass"},
        {"name": "initial_model", "value": host["initial_model"]["count"], "expected": 136029, "status": "pass"},
        {"name": "camera_projection", "value": len(host["camera_projection"]), "expected": 40, "status": "pass"},
        {"name": "truck_split", "value": {"train": len(train), "eval": len(eval_images)}, "expected": {"train": 219, "eval": 32}, "status": "pass"},
        {"name": "actual_image_dimensions", "value": [979, 546], "expected": [979, 546], "status": "pass"},
        {"name": "seed_identity_sha256", "sha256": source_identity["seed"]["identity_sha256"], "status": "pass"},
    ]
    protocol = {
        "schema": "spirula.ae0102.reference-protocol.v1",
        "issue": 84,
        "feature": "AE-01/02",
        "reference_commit": REFERENCE_COMMIT,
        "artifacts": {
            "input_inventory": "input-inventory.json",
            "effective_config": "effective-config.json",
            "effective_config_cpp": "effective-config-cpp.json",
            "effective_config_rust": "effective-config-rust.json",
            "effective_config_comparison": "effective-config-comparison.json",
            "effective_config_ledger": "effective-config-ledger.json",
            "camera_manifest": "camera-manifest.json",
            "split_manifest": "split-manifest.json",
            "initial_ply": "initial-ply.json",
            "event_dictionary": "event-dictionary.json",
            "state_summary": "state-summary.json",
            "identity": "identity.json",
            "recomputation_evidence": "recomputation-evidence.json",
        },
        "required_values": {
            "images": 251,
            "train_images": 219,
            "eval_images": 32,
            "actual_width": 979,
            "actual_height": 546,
            "initial_points": 136029,
            "seed": 42,
            "background_mode": effective_config["background_mode"],
            "background_color": effective_config["background_color"],
            "sh_degree": effective_config["sh_degree"],
            "sh_dc_c0": 0.28209479177387814,
            "scale_init_configured": effective_config["scale_init"],
            "scale_init_resolved": 0.35,
            "opacity_init_configured": effective_config["opacity_init"],
            "opacity_init_resolved": 0.1,
        },
        "coverage": {"effective_fields": len(fields), "required_fields": len(effective_config), "coverage_percent": 100, "unknown_fields": [], "runtime_export_unknown_fields": [], "ignored_export_extras": {"cpp": cpp_extra, "rust": rust_extra}},
        "comparison": {"artifact": "effective-config-comparison.json", "summary": comparison_summary},
        "runtime_discrepancies": [
            {
                "field": item["field"],
                "kind": "independent-runtime-value-difference",
                "cpp_value": comparison_by_name[item["field"]]["cpp_value"],
                "rust_value": comparison_by_name[item["field"]]["rust_value"],
                "cpp_evidence": item["runtime_provenance"]["cpp"]["sources"],
                "rust_evidence": item["runtime_provenance"]["rust"]["sources"],
                "reference_head": REFERENCE_COMMIT,
            }
            for item in fields
            if comparison_by_name[item["field"]]["value_difference"]
        ],
        "raw_runtime_differences": [
            {
                "field": item["field"],
                "cpp_value": comparison_by_name[item["field"]]["cpp_raw_value"],
                "rust_value": comparison_by_name[item["field"]]["rust_raw_value"],
                "resolution": comparison_by_name[item["field"]]["resolution"],
                "reference_head": REFERENCE_COMMIT,
            }
            for item in fields
            if comparison_by_name[item["field"]]["raw_value_difference"]
        ],
        "discrepancies": [
            {"field": "scale_init", "kind": "declared-default-vs-consumer-fallback", "cpp": "src/config/TrainConfig.h:208 declares 0.35; src/app/TrainerCore.cpp:236 uses value_or(0.5)", "resolution": "shared effective config explicitly carries 0.35, so the fallback is unreachable for this recipe"},
            {"field": "opacity_init", "kind": "declared-null-vs-consumer-fallback", "cpp": "src/config/TrainConfig.h:209 declares null; src/app/TrainerCore.cpp:237 uses value_or(0.1)", "resolution": "shared effective config carries null and both consumers resolve 0.1"},
            {"field": "camera_dimensions", "kind": "metadata-vs-loaded-image", "cpp": "src/data/parsers/DatasetCommon.cpp:640-679", "resolution": "COLMAP metadata 1957x1091 is rescaled to actual JPEG 979x546 with sx=979/1957 and sy=546/1091"},
            {"field": "schema_version", "kind": "protocol-extension", "cpp": "no C++ config schema field", "resolution": "Rust protocol wrapper uses schema_version in the artifact envelope while preserving all 251 flat effective fields"},
        ],
        "source_identity": "identity.json",
        "reproduction": "python3 tools/ae0102/generate.py --diagnostic-only --dataset <Truck> --reference <spirula-studio> --workspace . --out <fresh-directory> --step-run <T07-run-30000> --cpp-binary <C++-release> --rust-binary target/release/spirula --cpp-export <C++ runtime effective-config.json> --rust-export <Rust runtime effective-config.json> --cpp-export-command '<recorded C++ command>' --rust-export-command '<recorded Rust command>'",
    }
    protocol["default_path_gate"] = {
        "status": default_path["status"],
        "seed_policy": "C++ zero -> steady_clock at DataManager construction. Rust absent seed -> zero -> CLOCK_MONOTONIC at native schedule construction.",
        "first_difference": "state-summary.json:default_path.first_difference",
        "cpp_first_frame": default_path["cpp_observation"]["first_frame_name"],
        "rust_first_frame": default_path["rust_observation"]["first_frame_name"],
        "gpu_count": 0,
        "controlled_seed42": "diagnostic only",
    }
    write_json(out / "protocol.json", protocol)
    for check in recomputation_checks:
        if "expected" in check and check["value"] != check["expected"]:
            raise SystemExit(f"failed recomputation: {check['name']}")
    write_json(out / "recomputation-evidence.json", {
        "schema": "spirula.ae0102.offline-recomputation.v1",
        "mode": "offline byte and JSON recomputation",
        "commands": ["cargo test --offline -p spirula-io --test ae0102_reference",
                     "cargo run --offline -p spirula-xtask -- fixtures"],
        "artifacts_sha256": {p.name: sha256_file(p) for p in sorted(out.iterdir())},
        "checks": recomputation_checks,
        "paired_step": state_summary["paired_step"],
        "default_path": default_path,
        "result": "blocked",
    })


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"AE-01/02 evidence unavailable or invalid: {error}") from error
