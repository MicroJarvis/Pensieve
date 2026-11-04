"""WGSL-derived primitive envelopes for positive-normal results only (v1).

Sources (frozen):
- https://www.w3.org/TR/WGSL/#floating-point-accuracy
  snapshot SHA-256 fb2dba9e6c07884a60aa78424b561c5ed9c6997810edd1da37d6a08ae68623b4
- pow inherits exp2(y * log2(x))
- log2: abs error 2^-21 on [0.5, 2], else 3 ULP
- multiplication: results may be either adjacent f32 (unspecified mode)
- exp2: (3 + 2 * abs(z)) ULP
- division: 2.5 ULP when |denominator| in [2^-126, 2^126]

v1 admits only intervals whose *real-result* enclosure lies entirely inside
positive normals. Intermediate log / product / exp ranges that leave a
certifiable finite domain raise DomainError → UNCLASSIFIED. Crossing-zero
or subnormal result intervals are never PASS.
"""
from __future__ import annotations

from decimal import ROUND_CEILING, Decimal

from .f32util import INV_MAX_FIT_RATIO_BITS, bits_to_decimal
from .interval import (
    LN2,
    MAX_FINITE,
    MIN_NORMAL,
    Interval,
    directed,
    exp,
    expand,
    f32_round_interval,
    ln,
    ulp_upper,
)


class DomainError(ValueError):
    """Input or intermediate outside the v1 positive-normal contract domain."""


def _require_positive_normal(x: Decimal, label: str) -> None:
    if x < MIN_NORMAL or x > MAX_FINITE:
        raise DomainError(f"{label} outside positive-normal finite domain")


def _require_finite_interval(a: Interval, label: str) -> None:
    # Decimal paths here are finite; still reject non-positive width anomalies.
    if a.lo > a.hi:
        raise DomainError(f"{label} inverted interval")


def power_envelope(x: Decimal, power: Decimal) -> Interval:
    """Enclosure for pow(x, power) under WGSL composition, normals only."""
    _require_positive_normal(x, "base")
    if not power.is_finite():
        raise DomainError("nonfinite power")

    # Ideal log2 via ln/ln2 with Decimal padding.
    log_ideal = ln(Interval.exact(x)) / LN2
    _require_finite_interval(log_ideal, "log2 ideal")
    if Decimal("0.5") <= x <= Decimal(2):
        log_err = Decimal(2) ** -21
    else:
        log_err = directed(lambda: 3 * ulp_upper(log_ideal), ROUND_CEILING)
    log_iv = expand(log_ideal, log_err)
    _require_finite_interval(log_iv, "log2 enclosure")

    # y * log2(x) with adjacent-f32 brackets (unspecified mul rounding).
    prod = log_iv * Interval.exact(power)
    _require_finite_interval(prod, "log2*power product")
    z = f32_round_interval(prod)
    _require_finite_interval(z, "rounded product")

    # exp2(z) = exp(z * ln2)
    ideal = exp(z * LN2)
    _require_finite_interval(ideal, "exp2 ideal")
    # If the ideal image already leaves positive normals, do not classify.
    if ideal.hi < MIN_NORMAL or ideal.lo <= 0 or ideal.hi > MAX_FINITE:
        raise DomainError("exp2 ideal leaves positive-normal result domain")

    factor = directed(
        lambda: 3 + 2 * max(z.lo.copy_abs(), z.hi.copy_abs()), ROUND_CEILING
    )
    err = directed(lambda: factor * ulp_upper(ideal), ROUND_CEILING)
    out = expand(ideal, err)
    if not out.is_entirely_positive_normal() or out.lo <= 0:
        raise DomainError(
            "power result interval leaves positive-normal finite domain"
        )
    return out


def fit_envelope(x: Decimal, fit: Decimal) -> Interval:
    """Enclosure for x / max(fit, x * (1/10000)) with WGSL division accuracy."""
    _require_positive_normal(x, "fit numerator")
    if fit != 0:
        # Zero fit is allowed (denom falls back to x/10000); non-zero must be
        # at least min-normal in magnitude for v1.
        if fit.copy_abs() < MIN_NORMAL:
            raise DomainError("fit magnitude below min-normal")
        if fit.copy_abs() > MAX_FINITE:
            raise DomainError("fit outside finite domain")

    inv = bits_to_decimal(INV_MAX_FIT_RATIO_BITS)
    scaled = f32_round_interval(Interval.exact(x) * Interval.exact(inv))
    # den = max(fit, scaled) endpoint-wise for a positive fit; for fit<=0 use scaled.
    if fit > 0:
        den = Interval(max(scaled.lo, fit), max(scaled.hi, fit))
    else:
        den = scaled
    if den.lo < MIN_NORMAL or den.hi > (Decimal(2) ** 126):
        raise DomainError("uncertified division denominator")
    result = Interval.exact(x) / den
    out = expand(result, directed(lambda: Decimal("2.5") * ulp_upper(result), ROUND_CEILING))
    if not out.is_entirely_positive_normal() or out.lo <= 0:
        raise DomainError("fit result interval leaves positive-normal domain")
    return out
