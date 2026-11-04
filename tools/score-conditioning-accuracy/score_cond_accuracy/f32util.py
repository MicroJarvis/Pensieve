"""f32 bit helpers for offline contract checks."""
from __future__ import annotations

import math
import struct
from decimal import Decimal

MIN_NORMAL_BITS = 0x00800000
MAX_FINITE_BITS = 0x7F7FFFFF
ONE_BITS = 0x3F800000
PLUS_ZERO_BITS = 0x00000000
MINUS_ZERO_BITS = 0x80000000
# Host INV_MAX_FIT_RATIO = 1/10000 as f32 (Densify fit-cap).
INV_MAX_FIT_RATIO_BITS = 0x38D1B717


def bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_decimal(bits: int) -> Decimal:
    """Exact Decimal image of an f32 bit pattern (via float round-trip of that f32)."""
    return Decimal.from_float(bits_to_f32(bits))


def is_finite_bits(bits: int) -> bool:
    return ((bits >> 23) & 0xFF) != 0xFF


def is_positive_normal_bits(bits: int) -> bool:
    if not is_finite_bits(bits):
        return False
    if bits & 0x80000000:
        return False
    exp = (bits >> 23) & 0xFF
    return 1 <= exp <= 254


def is_signed_zero_bits(bits: int) -> bool:
    return (bits & 0x7FFFFFFF) == 0


def is_exact_one_bits(bits: int) -> bool:
    return bits == ONE_BITS


def require_u32_bits(value: object, label: str) -> int:
    """Reject bool / non-int / out-of-range without crashing on pack."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be int bits (bool rejected)")
    if not isinstance(value, int):
        raise ValueError(f"{label} must be int bits (got {type(value).__name__})")
    if not (0 <= value <= 0xFFFFFFFF):
        raise ValueError(f"{label} out of u32 range")
    return value


def require_finite_f32_bits(value: object, label: str) -> int:
    bits = require_u32_bits(value, label)
    if not is_finite_bits(bits):
        raise ValueError(f"{label} nonfinite bits rejected")
    return bits


def human_float_matches_bits(human: object, power_bits: int) -> bool:
    """Optional human float is allowed only if its f32 pack equals power_bits."""
    if isinstance(human, bool) or not isinstance(human, (int, float)):
        return False
    if isinstance(human, float) and not math.isfinite(human):
        return False
    # Reject values that cannot pack to f32.
    try:
        packed = f32_to_bits(float(human))
    except OverflowError:
        return False
    return packed == power_bits
