"""Fixed absolute 2e-5 comparison — independent of primitive envelopes.

Keeps original absolute-gate evidence visible. A primitive PASS must never
erase or re-label these misses as acceptance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .f32util import bits_to_f32

ABS_GATE = 2e-5


@dataclass
class AbsMiss:
    index: int
    which: str
    abs_delta: float
    native: float
    other: float


def abs_delta(native_bits: int, other_bits: int) -> float:
    return abs(bits_to_f32(native_bits) - bits_to_f32(other_bits))


def scan_holdout_abs(
    points: list[dict[str, Any]], threshold: float = ABS_GATE
) -> dict[str, Any]:
    misses: list[AbsMiss] = []
    for i, p in enumerate(points):
        for which, key in (("cpu", "cpu_bits"), ("gpu", "gpu_bits")):
            d = abs_delta(p["native_bits"], p[key])
            if d > threshold:
                misses.append(
                    AbsMiss(
                        index=i,
                        which=which,
                        abs_delta=d,
                        native=bits_to_f32(p["native_bits"]),
                        other=bits_to_f32(p[key]),
                    )
                )
    cpu = sum(1 for m in misses if m.which == "cpu")
    gpu = sum(1 for m in misses if m.which == "gpu")
    return {
        "threshold": threshold,
        "points": len(points),
        "cpu_vs_native_misses": cpu,
        "gpu_vs_native_misses": gpu,
        "miss_records": [
            {
                "index": m.index,
                "which": m.which,
                "abs_delta": m.abs_delta,
                "native": m.native,
                "other": m.other,
            }
            for m in misses[:64]  # bounded sample; counts remain total
        ],
        "miss_records_truncated": len(misses) > 64,
        "note": (
            "Absolute 2e-5 evidence is retained separately from primitive "
            "classification. Primitive PASS does not clear these misses."
        ),
    }
