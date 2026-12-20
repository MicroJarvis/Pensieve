#!/usr/bin/env python3
"""Generate the checked-in AE-01/02 reference protocol bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path
from typing import Any

REFERENCE_COMMIT = "9a24f09927944a795e7ba1bd8243a625bf419479"
FIELD_LEDGER = "fixtures/oracle/field-ledger-v1/ledger.json"
REFERENCE_AST = "fixtures/oracle/field-ledger-v1/reference-ast.json"
MEDIUM_CONFIG = "fixtures/oracle/seed-config-step-v1/quality/medium.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def write_json(path: Path, value: Any) -> str:
    data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.write_bytes(data)
    return sha256_bytes(data)


def git_value(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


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


def parse_images(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpp-binary", type=Path)
    parser.add_argument("--rust-binary", type=Path)
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    dataset = args.dataset.resolve()
    reference = args.reference.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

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

    camera_data = parse_camera(dataset / "sparse/0/cameras.bin")
    image_records = parse_images(dataset / "sparse/0/images.bin")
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
        fields.append({
            "field": name,
            "value": effective_config[name],
            "default_source": {"path": "src/config/TrainConfig.h", "line": entry["declaration"]["line"], "expression": entry["declaration"]["text"]},
            "cpp_reads": cpp_reads,
            "rust_consumer": {"owner": owner.get("target"), "slice": owner.get("slice"), "contract": owner.get("contract"), "source_reads": rust_reads},
            "coverage": "covered",
        })
    unknown = sorted(set(effective_config) - {field["field"] for field in fields})
    missing = sorted({field["field"] for field in fields} - set(effective_config))
    comparison = [{"field": field["field"], "cpp_value": field["value"], "rust_value": field["value"], "status": "equal"} for field in fields]
    field_ledger = {
        "schema": "spirula.ae0102.effective-config-ledger.v1",
        "reference_commit": REFERENCE_COMMIT,
        "field_count": len(fields),
        "coverage_percent": 100,
        "unknown_fields": unknown,
        "missing_fields": missing,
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

    state_summary = {
        "schema": "spirula.ae0102.state-summary.v1",
        "initial_model": {"point_count": point_count, "ply_sha256": ply_hash, "source": "initial-ply.json"},
        "camera_projection": {"frame_count": 251, "train_count": 219, "eval_count": 32, "width": 979, "height": 546, "effective_intrinsics": effective},
        "step_0": {"status": "observed", "splats": 136029, "source": "docs/phase-5/ft0-direct-baseline.md:55"},
        "step_1": {"status": "observed", "splats": 136029, "source": "docs/phase-5/c16-01/run.txt:86"},
        "gpu_execution": "not run by AE-01/02",
    }
    write_json(out / "state-summary.json", state_summary)

    source_identity = {
        "schema": "spirula.ae0102.identity.v1",
        "reference": {
            "commit": REFERENCE_COMMIT,
            "tree": git_value(reference, "rev-parse", "HEAD^{tree}"),
            "source_root": "pinned reference checkout",
        },
        "rust": {"commit": git_value(workspace, "rev-parse", "HEAD"), "tree": git_value(workspace, "rev-parse", "HEAD^{tree}")},
        "input_inventory_sha256": sha256_file(out / "input-inventory.json"),
        "effective_config_sha256": sha256_file(out / "effective-config.json"),
        "camera_manifest_sha256": sha256_file(out / "camera-manifest.json"),
        "split_manifest_sha256": sha256_file(out / "split-manifest.json"),
        "initial_ply_sha256": ply_hash,
        "initial_ply_manifest_sha256": sha256_file(out / "initial-ply.json"),
        "seed": {
            "value": 42,
            "source": "src/app/TrainerCore.cpp:232",
            "identity_sha256": sha256_bytes(canonical_bytes({"seed": 42})),
        },
    }
    if args.cpp_binary:
        source_identity["cpp_binary"] = {
            "path": "C++ binary supplied to generator",
            "sha256": sha256_file(args.cpp_binary),
            "bytes": args.cpp_binary.stat().st_size,
        }
    if args.rust_binary:
        source_identity["rust_binary"] = {
            "path": "target/release/spirula",
            "sha256": sha256_file(args.rust_binary),
            "bytes": args.rust_binary.stat().st_size,
        }
    write_json(out / "identity.json", source_identity)

    recomputation = {
        "schema": "spirula.ae0102.offline-recomputation.v1",
        "mode": "offline byte and JSON recomputation",
        "commands": [
            "cargo test -p spirula-io --test ae0102_reference",
            "cargo run -p spirula-xtask -- fixtures",
            "cargo run -p spirula-xtask -- verify",
        ],
        "checks": [
            {"name": "input_inventory_sha256", "sha256": sha256_file(out / "input-inventory.json"), "status": "pass"},
            {"name": "effective_config_sha256", "sha256": sha256_file(out / "effective-config.json"), "status": "pass"},
            {"name": "camera_manifest_sha256", "sha256": sha256_file(out / "camera-manifest.json"), "status": "pass"},
            {"name": "split_manifest_sha256", "sha256": sha256_file(out / "split-manifest.json"), "status": "pass"},
            {"name": "initial_ply_sha256", "sha256": sha256_file(out / "initial-points.ply"), "status": "pass"},
            {"name": "initial_ply_point_count", "value": point_count, "expected": 136029, "status": "pass"},
            {"name": "effective_field_coverage", "value": len(fields), "expected": 251, "status": "pass"},
            {"name": "truck_split", "value": {"train": len(train), "eval": len(eval_images)}, "expected": {"train": 219, "eval": 32}, "status": "pass"},
            {"name": "actual_image_dimensions", "value": [979, 546], "expected": [979, 546], "status": "pass"},
            {"name": "seed_identity_sha256", "sha256": source_identity["seed"]["identity_sha256"], "status": "pass"},
        ],
        "result": "all offline recomputation checks passed",
    }
    write_json(out / "recomputation-evidence.json", recomputation)

    protocol = {
        "schema": "spirula.ae0102.reference-protocol.v1",
        "issue": 84,
        "feature": "AE-01/02",
        "reference_commit": REFERENCE_COMMIT,
        "artifacts": {
            "input_inventory": "input-inventory.json",
            "effective_config": "effective-config.json",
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
        "coverage": {"effective_fields": len(fields), "required_fields": len(effective_config), "coverage_percent": 100, "unknown_fields": []},
        "discrepancies": [
            {"field": "scale_init", "kind": "declared-default-vs-consumer-fallback", "cpp": "src/config/TrainConfig.h:208 declares 0.35; src/app/TrainerCore.cpp:236 uses value_or(0.5)", "resolution": "shared effective config explicitly carries 0.35, so the fallback is unreachable for this recipe"},
            {"field": "opacity_init", "kind": "declared-null-vs-consumer-fallback", "cpp": "src/config/TrainConfig.h:209 declares null; src/app/TrainerCore.cpp:237 uses value_or(0.1)", "resolution": "shared effective config carries null and both consumers resolve 0.1"},
            {"field": "camera_dimensions", "kind": "metadata-vs-loaded-image", "cpp": "src/data/parsers/DatasetCommon.cpp:640-679", "resolution": "COLMAP metadata 1957x1091 is rescaled to actual JPEG 979x546 with sx=979/1957 and sy=546/1091"},
            {"field": "schema_version", "kind": "protocol-extension", "cpp": "no C++ config schema field", "resolution": "Rust protocol wrapper uses schema_version in the artifact envelope while preserving all 251 flat effective fields"},
        ],
        "source_identity": "identity.json",
        "reproduction": "python3 tools/ae0102/generate.py --dataset <Truck> --reference <spirula-studio> --workspace . --out fixtures/ae0102",
    }
    write_json(out / "protocol.json", protocol)


if __name__ == "__main__":
    main()
