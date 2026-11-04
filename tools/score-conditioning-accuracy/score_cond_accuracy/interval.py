"""Directed Decimal interval arithmetic for offline enclosures.

Decimal.ln / Decimal.exp are documented as correctly rounded HALF_EVEN
(https://docs.python.org/3/library/decimal.html). Each transcendental result
is padded by one full decimal unit in the working precision before outward
endpoint arithmetic. This is a conservative diagnostic enclosure, not a
formal real-interval proof library.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext

from .f32util import MAX_FINITE_BITS, bits_to_decimal

PREC = 100
MIN_NORMAL = bits_to_decimal(0x00800000)
MAX_FINITE = bits_to_decimal(MAX_FINITE_BITS)


def directed(op, mode: str) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = mode
        return op()


@dataclass(frozen=True)
class Interval:
    lo: Decimal
    hi: Decimal

    @staticmethod
    def exact(x: Decimal | int | float | str) -> "Interval":
        v = Decimal(x) if not isinstance(x, Decimal) else x
        return Interval(v, v)

    def __add__(self, other: "Interval | Decimal") -> "Interval":
        b = other if isinstance(other, Interval) else Interval.exact(other)
        return Interval(
            directed(lambda: self.lo + b.lo, ROUND_FLOOR),
            directed(lambda: self.hi + b.hi, ROUND_CEILING),
        )

    def __neg__(self) -> "Interval":
        return Interval(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other: "Interval | Decimal") -> "Interval":
        return self + (-(other if isinstance(other, Interval) else Interval.exact(other)))

    def __mul__(self, other: "Interval | Decimal") -> "Interval":
        b = other if isinstance(other, Interval) else Interval.exact(other)
        pairs = [(x, y) for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Interval(
            min(directed(lambda xy=xy: xy[0] * xy[1], ROUND_FLOOR) for xy in pairs),
            max(directed(lambda xy=xy: xy[0] * xy[1], ROUND_CEILING) for xy in pairs),
        )

    def __truediv__(self, other: "Interval | Decimal") -> "Interval":
        b = other if isinstance(other, Interval) else Interval.exact(other)
        if b.lo <= 0 <= b.hi:
            raise ValueError("uncertified denominator interval spans zero")
        pairs = [(x, y) for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Interval(
            min(directed(lambda xy=xy: xy[0] / xy[1], ROUND_FLOOR) for xy in pairs),
            max(directed(lambda xy=xy: xy[0] / xy[1], ROUND_CEILING) for xy in pairs),
        )

    def contains(self, x: Decimal) -> bool:
        return self.lo <= x <= self.hi

    def is_entirely_positive_normal(self) -> bool:
        return self.lo >= MIN_NORMAL and self.hi <= MAX_FINITE


def transcend(x: Decimal, op: str) -> Interval:
    with localcontext() as ctx:
        ctx.prec = PREC
        y = getattr(x, op)()
    # Pad a full unit (not half) around correctly rounded HALF_EVEN result.
    unit = Decimal(1).scaleb(y.adjusted() - PREC + 1)
    return Interval(
        directed(lambda: y - unit, ROUND_FLOOR),
        directed(lambda: y + unit, ROUND_CEILING),
    )


def ln(a: Interval) -> Interval:
    if a.lo <= 0:
        raise ValueError("uncertified log domain")
    return Interval(transcend(a.lo, "ln").lo, transcend(a.hi, "ln").hi)


def exp(a: Interval) -> Interval:
    return Interval(transcend(a.lo, "exp").lo, transcend(a.hi, "exp").hi)


LN2 = ln(Interval.exact(2))


def bracket_f32(x: Decimal) -> tuple[Decimal, Decimal]:
    """Adjacent f32 values enclosing x (WGSL correctly-rounded brackets)."""
    if x < 0:
        lo, hi = bracket_f32(x.copy_negate())
        return hi.copy_negate(), lo.copy_negate()
    if x > MAX_FINITE:
        raise ValueError("uncertified f32 overflow")
    lo_bits, hi_bits = 0, MAX_FINITE_BITS
    while lo_bits < hi_bits:
        mid = (lo_bits + hi_bits + 1) // 2
        if bits_to_decimal(mid) <= x:
            lo_bits = mid
        else:
            hi_bits = mid - 1
    a = bits_to_decimal(lo_bits)
    if a == x:
        return a, a
    return a, bits_to_decimal(lo_bits + 1)


def f32_round_interval(a: Interval) -> Interval:
    lo0, lo1 = bracket_f32(a.lo)
    hi0, hi1 = bracket_f32(a.hi)
    return Interval(min(lo0, lo1, hi0, hi1), max(lo0, lo1, hi0, hi1))


def ulp_upper(a: Interval) -> Decimal:
    """Conservative ULP upper bound at the largest magnitude in `a`."""
    x = max(a.lo.copy_abs(), a.hi.copy_abs())
    lo, hi = bracket_f32(x)
    if lo != hi:
        return hi - lo
    bits = struct_bits(float(x))
    if bits == 0:
        return bits_to_decimal(1)
    spacings = [x - bits_to_decimal(bits - 1)]
    if bits < MAX_FINITE_BITS:
        spacings.append(bits_to_decimal(bits + 1) - x)
    return max(spacings)


def struct_bits(x: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", x))[0]


def expand(a: Interval, error: Decimal) -> Interval:
    return Interval(
        directed(lambda: a.lo - error, ROUND_FLOOR),
        directed(lambda: a.hi + error, ROUND_CEILING),
    )
