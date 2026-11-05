"""Schema validation and resource bounds for primitive-contract-v1."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import CONTRACT_ID
from .f32util import (
    human_float_matches_bits,
    is_finite_bits,
    require_u32_bits,
)

# Hard caps so a hostile/malformed fixture cannot blow memory/time.
MAX_POINTS = 4096
MAX_BYTES = 2_000_000

ALLOWED_ROOT_KEYS = frozenset(
    {
        "schema",
        "contract",
        "seed",
        "seed_hex",
        "raw_capture_reported_seed",
        "seed_metadata_note",
        "protocol",
        "wgsl_accuracy_url",
        "wgsl_snapshot_sha256",
        "points",
    }
)
ALLOWED_POINT_KEYS = frozenset(
    {
        "mode",
        "x_bits",  # deprecated alias; must equal native_in_bits when present
        "native_in_bits",
        "cpu_in_bits",
        "gpu_in_bits",
        "native_bits",
        "cpu_bits",
        "gpu_bits",
        "power_bits",
        "power",  # optional human float; must match power_bits
        "fit_bits",
    }
)
REQUIRED_ROOT = (
    "schema",
    "contract",
    "seed",
    "raw_capture_reported_seed",
    "protocol",
    "points",
)
REQUIRED_POINT_COMMON = (
    "mode",
    "native_in_bits",
    "cpu_in_bits",
    "gpu_in_bits",
    "native_bits",
    "cpu_bits",
    "gpu_bits",
)

ACTUAL_SEED = 0x51EEDA12
ACTUAL_SEED_HEX = "0x51eeda12"
RAW_CAPTURE_REPORTED_SEED = 1374603794
FROZEN_WGSL_ACCURACY_URL = "https://www.w3.org/TR/WGSL/#floating-point-accuracy"
FROZEN_WGSL_SNAPSHOT_SHA256 = (
    "fb2dba9e6c07884a60aa78424b561c5ed9c6997810edd1da37d6a08ae68623b4"
)


class SchemaError(ValueError):
    pass


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise SchemaError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_nonfinite_constant(name: str) -> None:
    raise SchemaError(f"JSON nonfinite constant {name!r} rejected")


def loads_strict(text: str) -> dict[str, Any]:
    try:
        doc = json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_nonfinite_constant,
        )
    except json.JSONDecodeError as exc:
        raise SchemaError(f"invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise SchemaError("holdout root must be object")
    return doc


def read_holdout_bytes(path: Path, max_bytes: int = MAX_BYTES) -> bytes:
    """Bounded read: at most max_bytes+1 before parse; size is not trusted alone."""
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise SchemaError(f"holdout exceeds byte budget {max_bytes}")
    return raw


def validate_holdout_document(doc: dict[str, Any], raw_bytes: int | None = None) -> None:
    if not isinstance(doc, dict):
        raise SchemaError("holdout root must be object")
    if raw_bytes is not None and raw_bytes > MAX_BYTES:
        raise SchemaError(f"holdout exceeds byte budget {MAX_BYTES}")
    unknown = set(doc.keys()) - ALLOWED_ROOT_KEYS
    if unknown:
        raise SchemaError(f"unknown root fields {sorted(unknown)}")
    for field in REQUIRED_ROOT:
        if field not in doc:
            raise SchemaError(f"missing field {field}")
    if doc.get("schema") != "spirula.primitive-holdout.v1":
        raise SchemaError("unexpected holdout schema")
    if doc.get("contract") != CONTRACT_ID:
        raise SchemaError("unexpected contract id")
    seed = doc["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SchemaError("seed must be int")
    if seed != ACTUAL_SEED:
        raise SchemaError(
            "seed must be actual generator 0x51eeda12 (1374607890); "
            "see raw_capture_reported_seed for immutable mislabel"
        )
    protocol = doc["protocol"]
    if not isinstance(protocol, str) or not protocol.strip():
        raise SchemaError("protocol must be a non-empty string")
    if "seed_hex" in doc:
        seed_hex = doc["seed_hex"]
        if not isinstance(seed_hex, str):
            raise SchemaError("seed_hex must be string")
        if seed_hex.lower() != ACTUAL_SEED_HEX:
            raise SchemaError(
                f"seed_hex must be {ACTUAL_SEED_HEX} to match actual generator seed"
            )
    if "seed_metadata_note" in doc and not isinstance(doc["seed_metadata_note"], str):
        raise SchemaError("seed_metadata_note must be string")
    raw_seed = doc["raw_capture_reported_seed"]
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise SchemaError("raw_capture_reported_seed must be int")
    if raw_seed != RAW_CAPTURE_REPORTED_SEED:
        raise SchemaError(
            "raw_capture_reported_seed must preserve immutable mislabel 1374603794"
        )
    # Optional provenance claims must match the frozen WGSL snapshot exactly.
    if "wgsl_accuracy_url" in doc:
        url = doc["wgsl_accuracy_url"]
        if not isinstance(url, str) or url != FROZEN_WGSL_ACCURACY_URL:
            raise SchemaError("wgsl_accuracy_url must match frozen WGSL accuracy URL")
    if "wgsl_snapshot_sha256" in doc:
        digest = doc["wgsl_snapshot_sha256"]
        if not isinstance(digest, str) or digest.lower() != FROZEN_WGSL_SNAPSHOT_SHA256:
            raise SchemaError(
                "wgsl_snapshot_sha256 must match frozen WGSL snapshot digest"
            )
    if ("wgsl_accuracy_url" in doc) ^ ("wgsl_snapshot_sha256" in doc):
        raise SchemaError(
            "wgsl_accuracy_url and wgsl_snapshot_sha256 must be claimed together"
        )
    points = doc["points"]
    if not isinstance(points, list):
        raise SchemaError("points must be a list")
    if len(points) > MAX_POINTS:
        raise SchemaError(f"points exceed budget {MAX_POINTS}")
    if len(points) == 0:
        raise SchemaError("empty points")
    for i, point in enumerate(points):
        validate_point(point, index=i)


def _bits_field(point: dict[str, Any], key: str, where: str) -> int:
    try:
        bits = require_u32_bits(point[key], f"{where}.{key}")
    except ValueError as exc:
        raise SchemaError(str(exc)) from exc
    if not is_finite_bits(bits):
        raise SchemaError(f"{where}.{key} nonfinite bits rejected")
    return bits


def validate_point(point: dict[str, Any], index: int | None = None) -> None:
    where = f"point[{index}]" if index is not None else "point"
    if not isinstance(point, dict):
        raise SchemaError(f"{where} must be object")
    unknown = set(point.keys()) - ALLOWED_POINT_KEYS
    if unknown:
        raise SchemaError(f"{where} unknown fields {sorted(unknown)}")
    for field in REQUIRED_POINT_COMMON:
        if field not in point:
            raise SchemaError(f"{where} missing {field}")
    mode = point["mode"]
    if mode not in ("power", "fit"):
        raise SchemaError(f"{where} unknown mode {mode!r}")
    for key in (
        "native_in_bits",
        "cpu_in_bits",
        "gpu_in_bits",
        "native_bits",
        "cpu_bits",
        "gpu_bits",
    ):
        _bits_field(point, key, where)
    if "x_bits" in point:
        xb = _bits_field(point, "x_bits", where)
        if xb != point["native_in_bits"]:
            raise SchemaError(f"{where}.x_bits must equal native_in_bits")
    if mode == "power":
        if "power_bits" not in point:
            raise SchemaError(f"{where} power mode requires power_bits")
        pb = _bits_field(point, "power_bits", where)
        if "power" in point:
            if not human_float_matches_bits(point["power"], pb):
                raise SchemaError(
                    f"{where}.power must be omitted or match canonical f32 power_bits"
                )
    else:
        if "power_bits" in point or "power" in point:
            raise SchemaError(f"{where} fit mode forbids power fields")
        if "fit_bits" not in point:
            raise SchemaError(f"{where} fit mode requires fit_bits")
        _bits_field(point, "fit_bits", where)
