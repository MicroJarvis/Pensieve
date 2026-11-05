"""Aggregate dual strict-abs + primitive classification reports."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import CONTRACT_ID, CONTRACT_VERSION
from .classify import Status, classify_point
from .schema import (
    SchemaError,
    loads_strict,
    read_holdout_bytes,
    validate_holdout_document,
)
from .strict_abs import scan_holdout_abs


def load_holdout(path: Path) -> dict[str, Any]:
    raw = read_holdout_bytes(path)
    doc = loads_strict(raw.decode("utf-8"))
    validate_holdout_document(doc, raw_bytes=len(raw))
    return doc


def classify_holdout(doc: dict[str, Any]) -> dict[str, Any]:
    # Public boundary: always re-validate (callers may pass raw dicts).
    validate_holdout_document(doc)
    points = doc["points"]
    counts: Counter[str] = Counter()
    by_backend: dict[str, Counter[str]] = {
        "native": Counter(),
        "cpu": Counter(),
        "gpu": Counter(),
    }
    failures: list[dict[str, Any]] = []
    unclassified_samples: list[dict[str, Any]] = []
    for i, point in enumerate(points):
        for which in ("native", "cpu", "gpu"):
            verdict = classify_point(point, which)
            counts[verdict.status.value] += 1
            by_backend[which][verdict.status.value] += 1
            if verdict.status in (Status.FAIL, Status.REJECT):
                if len(failures) < 64:
                    failures.append(
                        {"index": i, "which": which, **verdict.to_dict(), "point": _brief(point)}
                    )
            elif verdict.status == Status.UNCLASSIFIED:
                if len(unclassified_samples) < 32:
                    unclassified_samples.append(
                        {"index": i, "which": which, **verdict.to_dict(), "point": _brief(point)}
                    )
    total = sum(counts.values())
    pass_n = counts.get(Status.PASS.value, 0)
    unclass_n = counts.get(Status.UNCLASSIFIED.value, 0)
    fail_n = counts.get(Status.FAIL.value, 0) + counts.get(Status.REJECT.value, 0)
    all_classified_pass = total > 0 and pass_n == total
    incomplete = unclass_n > 0 or (total > 0 and pass_n + fail_n + unclass_n < total)
    return {
        "contract": CONTRACT_ID,
        "contract_version": CONTRACT_VERSION,
        "points": len(points),
        "classifications_total": dict(counts),
        "by_backend": {k: dict(v) for k, v in by_backend.items()},
        "failures": failures,
        "unclassified_samples": unclassified_samples,
        "all_classified_pass": all_classified_pass,
        "incomplete": incomplete or (total > 0 and pass_n == 0 and fail_n == 0),
        "limits": {
            "proves": (
                "Per-scalar power/fit results for positive-normal inputs may lie "
                "inside a WGSL-derived enclosure, or match exact power=±0/1 branches, "
                "after hard equality of native/cpu/gpu preprimitive input bits."
            ),
            "prerequisites": (
                "Trusted capture must supply per-backend input bits; this checker "
                "FAIL/REJECTs before envelopes when those bits diverge. It still does "
                "not validate quantile rank, clip branch, FTZ, or unknown strategies."
            ),
            "exclusions": (
                "Subnormal/FTZ/zero/negative/nonfinite/overflow and unknown strategy "
                "divergences are UNCLASSIFIED or REJECT — never PASS. Unknown "
                "strategy changes cannot be validated by a primitive envelope."
            ),
            "not_a_proof": (
                "Decimal transcendental padding is a conservative diagnostic, not a "
                "machine-checked real-interval proof. Scalar PASS is not product parity."
            ),
        },
    }


def _brief(point: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "mode",
        "power_bits",
        "power",
        "native_in_bits",
        "cpu_in_bits",
        "gpu_in_bits",
        "fit_bits",
        "native_bits",
        "cpu_bits",
        "gpu_bits",
    )
    return {k: point[k] for k in keys if k in point}


def full_report(path: Path) -> dict[str, Any]:
    try:
        doc = load_holdout(path)
    except (SchemaError, UnicodeDecodeError, OSError) as exc:
        return {
            "ok": False,
            "schema_ok": False,
            "all_classified_pass": False,
            "incomplete": True,
            "error": str(exc),
            "contract": CONTRACT_ID,
        }
    primitive = classify_holdout(doc)
    strict = scan_holdout_abs(doc["points"])
    # `ok` means schema valid AND every classification PASS — not merely
    # "document parsed". Incomplete / UNCLASSIFIED must never look like ok.
    # Absolute 2e-5 misses stay visible separately and do not set ok by themselves.
    primitive_ok = bool(primitive["all_classified_pass"]) and not bool(
        primitive["incomplete"]
    )
    return {
        "ok": primitive_ok,
        "schema_ok": True,
        "all_classified_pass": primitive["all_classified_pass"],
        "incomplete": primitive["incomplete"],
        "fixture": str(path),
        "seed": doc.get("seed"),
        "raw_capture_reported_seed": doc.get("raw_capture_reported_seed"),
        "protocol": doc.get("protocol"),
        "strict_abs_2e5": strict,
        "primitive": primitive,
        "historical_absolute_gate_note": (
            "Production conditioning absolute gate remains 2e-5 with known "
            "classic/options/boundary misses. This offline holdout is a separate "
            "primitive sample; holdout abs misses (if any) and production gate "
            "misses are both retained as evidence, not waived by envelopes. "
            "Scalar PASS / ok=true is not product parity and does not complete "
            "the accuracy contract while abs misses remain."
        ),
    }
