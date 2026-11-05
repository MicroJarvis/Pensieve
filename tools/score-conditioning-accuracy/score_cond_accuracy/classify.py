"""Primitive classification: PASS / FAIL / UNCLASSIFIED / REJECT."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from enum import Enum
from typing import Any

from .envelopes import DomainError, fit_envelope, power_envelope
from .f32util import (
    ONE_BITS,
    bits_to_decimal,
    human_float_matches_bits,
    is_finite_bits,
    is_positive_normal_bits,
    is_signed_zero_bits,
    require_u32_bits,
)
from .schema import SchemaError, validate_point

# Bound Decimal working precision / power magnitude for offline cost control.
_MAX_ABS_POWER = Decimal(65536)
_DECIMAL_PREC = 100


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNCLASSIFIED = "UNCLASSIFIED"
    REJECT = "REJECT"


@dataclass(frozen=True)
class Verdict:
    status: Status
    reason: str
    lo: str | None = None
    hi: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


def _reject(reason: str) -> Verdict:
    return Verdict(Status.REJECT, reason)


def _fail(reason: str) -> Verdict:
    return Verdict(Status.FAIL, reason)


def _unclassified(reason: str) -> Verdict:
    return Verdict(Status.UNCLASSIFIED, reason)


def _parse_bits(value: object, label: str) -> int | Verdict:
    try:
        bits = require_u32_bits(value, label)
    except ValueError as exc:
        return _reject(str(exc))
    if not is_finite_bits(bits):
        return _reject(f"{label} nonfinite bits outside primitive-contract-v1")
    return bits


def classify_power(
    x_bits: object,
    power_bits: object,
    out_bits: object,
    *,
    power: object | None = None,
) -> Verdict:
    """Classify pow using authoritative f32 `power_bits` (not unbounded f64)."""
    xb = _parse_bits(x_bits, "x_bits")
    if isinstance(xb, Verdict):
        return xb
    pb = _parse_bits(power_bits, "power_bits")
    if isinstance(pb, Verdict):
        return pb
    ob = _parse_bits(out_bits, "out_bits")
    if isinstance(ob, Verdict):
        return ob

    if power is not None and not human_float_matches_bits(power, pb):
        return _reject("optional power float must match canonical f32 power_bits")

    if not is_positive_normal_bits(xb):
        return _unclassified("base outside positive-normal domain")

    # Exact branch bypasses — ±0.0 and +1.0f only; no broad pow envelope.
    if pb == ONE_BITS:
        if ob == xb:
            return Verdict(Status.PASS, "power=1 exact identity bits")
        return _fail("power=1 requires identical input/output bits")
    if is_signed_zero_bits(pb):
        if ob == ONE_BITS:
            return Verdict(
                Status.PASS, "power=±0 exact one for positive-normal base"
            )
        return _fail("power=±0 requires exactly 1.0 bits")

    if not is_positive_normal_bits(ob):
        return _unclassified("observed result outside positive-normal domain")

    power_dec = bits_to_decimal(pb)
    if power_dec.copy_abs() > _MAX_ABS_POWER:
        return _unclassified("power magnitude outside offline cost bound")

    try:
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            bound = power_envelope(bits_to_decimal(xb), power_dec)
    except (DomainError, ValueError, ArithmeticError, OverflowError) as exc:
        return _unclassified(str(exc))

    y = bits_to_decimal(ob)
    if bound.contains(y):
        return Verdict(
            Status.PASS, "within WGSL-derived power envelope", str(bound.lo), str(bound.hi)
        )
    return Verdict(
        Status.FAIL,
        "outside WGSL-derived power envelope",
        str(bound.lo),
        str(bound.hi),
    )


def classify_fit(x_bits: object, fit_bits: object, out_bits: object) -> Verdict:
    xb = _parse_bits(x_bits, "x_bits")
    if isinstance(xb, Verdict):
        return xb
    fb = _parse_bits(fit_bits, "fit_bits")
    if isinstance(fb, Verdict):
        return fb
    ob = _parse_bits(out_bits, "out_bits")
    if isinstance(ob, Verdict):
        return ob

    if not is_positive_normal_bits(xb):
        return _unclassified("numerator outside positive-normal domain")
    if not is_positive_normal_bits(ob):
        return _unclassified("observed fit result outside positive-normal domain")

    try:
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            bound = fit_envelope(bits_to_decimal(xb), bits_to_decimal(fb))
    except (DomainError, ValueError, ArithmeticError, OverflowError) as exc:
        return _unclassified(str(exc))

    y = bits_to_decimal(ob)
    if bound.contains(y):
        return Verdict(
            Status.PASS, "within WGSL-derived fit envelope", str(bound.lo), str(bound.hi)
        )
    return Verdict(
        Status.FAIL,
        "outside WGSL-derived fit envelope",
        str(bound.lo),
        str(bound.hi),
    )


def preprimitive_input_identity(point: dict[str, Any]) -> Verdict | None:
    """Hard-compare per-backend input bits before any envelope.

    Returns a FAIL/REJECT verdict when inputs diverge or are malformed;
    None when identity holds.
    """
    required = ("native_in_bits", "cpu_in_bits", "gpu_in_bits")
    if any(k not in point for k in required):
        return _reject("missing per-backend input bits")
    parsed: dict[str, int] = {}
    for key in required:
        bits = _parse_bits(point[key], key)
        if isinstance(bits, Verdict):
            return bits
        parsed[key] = bits
    if not (parsed["native_in_bits"] == parsed["cpu_in_bits"] == parsed["gpu_in_bits"]):
        return _fail(
            "preprimitive input bits diverge across native/cpu/gpu "
            "(identity required before envelopes; not a proximity check)"
        )
    return None


def classify_point(point: dict[str, Any], which: str = "native") -> Verdict:
    """Classify one holdout/fixture point against native|cpu|gpu *output* bits.

    Public API applies the same point validator as holdout documents (unknown
    fields / malformed bits → REJECT), then hard preprimitive identity, then
    envelopes.
    """
    if which not in ("native", "cpu", "gpu"):
        return _reject(f"unknown backend {which!r}")
    try:
        validate_point(point)
    except SchemaError as exc:
        return _reject(str(exc))

    out_key = {"native": "native_bits", "cpu": "cpu_bits", "gpu": "gpu_bits"}[which]
    in_key = {
        "native": "native_in_bits",
        "cpu": "cpu_in_bits",
        "gpu": "gpu_in_bits",
    }[which]

    identity = preprimitive_input_identity(point)
    if identity is not None:
        return identity

    # Bind the envelope to this backend's exact input bits (post-identity).
    # Do not substitute another backend's bits or a float proximity proxy.
    x_bits = point[in_key]
    mode = point["mode"]
    if mode == "power":
        # power_bits is canonical; optional human `power` is display-only and
        # must already match (checked inside classify_power / schema).
        return classify_power(
            x_bits,
            point["power_bits"],
            point[out_key],
            power=point.get("power"),
        )
    if mode == "fit":
        return classify_fit(x_bits, point["fit_bits"], point[out_key])
    # Unknown strategy / rank / branch labels cannot be rebranded as power/fit.
    return _reject(f"unknown primitive mode {mode!r}; branch/rank drift rejected")
