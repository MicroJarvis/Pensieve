"""Domain / binade / branch edge tests for primitive-contract-v1."""
from __future__ import annotations

import struct
import unittest
from decimal import Decimal
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_cond_accuracy.classify import Status, classify_fit, classify_power  # noqa: E402
from score_cond_accuracy.envelopes import DomainError, power_envelope  # noqa: E402
from score_cond_accuracy.f32util import ONE_BITS, MINUS_ZERO_BITS, f32_to_bits  # noqa: E402


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


class EdgeTests(unittest.TestCase):
    def test_power_one_requires_exact_bits(self):
        x = bits(2.5)
        self.assertEqual(classify_power(x, bits(1.0), x).status, Status.PASS)
        self.assertEqual(classify_power(x, bits(1.0), bits(2.5000002)).status, Status.FAIL)

    def test_power_plus_zero_requires_exact_one(self):
        x = bits(3.0)
        self.assertEqual(classify_power(x, 0, ONE_BITS).status, Status.PASS)
        self.assertEqual(classify_power(x, 0, x).status, Status.FAIL)

    def test_power_minus_zero_requires_exact_one(self):
        x = bits(3.0)
        self.assertEqual(classify_power(x, MINUS_ZERO_BITS, ONE_BITS).status, Status.PASS)
        self.assertEqual(classify_power(x, MINUS_ZERO_BITS, x).status, Status.FAIL)

    def test_large_finite_f64_power_rejects_without_crash(self):
        v = classify_power(0x40000000, 1e300, 0x3F800000)
        self.assertEqual(v.status, Status.REJECT)
        self.assertIn("power_bits", v.reason)

    def test_optional_power_float_must_match_bits(self):
        x = bits(2.0)
        pb = bits(2.0)
        # Human display must match canonical f32 power_bits.
        bad = classify_power(x, pb, bits(4.0), power=3.0)
        self.assertEqual(bad.status, Status.REJECT)
        # bool / nonfinite human power rejected.
        self.assertEqual(
            classify_power(x, pb, bits(4.0), power=True).status, Status.REJECT
        )
        self.assertEqual(
            classify_power(x, pb, bits(4.0), power=float("nan")).status, Status.REJECT
        )
        self.assertEqual(
            classify_power(x, pb, bits(4.0), power=1e300).status, Status.REJECT
        )

    def test_nan_power_bits_rejected(self):
        self.assertEqual(
            classify_power(bits(2.0), 0x7FC00000, bits(4.0)).status, Status.REJECT
        )

    def test_bool_bits_rejected(self):
        self.assertEqual(classify_power(True, bits(2.0), bits(4.0)).status, Status.REJECT)
        self.assertEqual(
            classify_power(bits(2.0), True, bits(4.0)).status, Status.REJECT
        )

    def test_min_normal_squared_is_unclassified(self):
        mn = 0x00800000
        v = classify_power(mn, bits(2.0), bits(0.0))
        self.assertEqual(v.status, Status.UNCLASSIFIED)
        with self.assertRaises(DomainError):
            power_envelope(
                Decimal.from_float(struct.unpack("<f", struct.pack("<I", mn))[0]),
                Decimal(2),
            )

    def test_subnormal_base_unclassified(self):
        self.assertEqual(classify_power(1, bits(2.0), ONE_BITS).status, Status.UNCLASSIFIED)

    def test_zero_base_unclassified(self):
        self.assertEqual(classify_power(0, bits(2.0), 0).status, Status.UNCLASSIFIED)

    def test_negative_base_unclassified(self):
        self.assertEqual(
            classify_power(bits(-2.0), bits(2.0), bits(4.0)).status, Status.UNCLASSIFIED
        )

    def test_nonfinite_out_rejected(self):
        nan = 0x7FC00000
        self.assertEqual(classify_power(bits(2.0), bits(2.0), nan).status, Status.REJECT)

    def test_binade_one_squared(self):
        x = bits(1.0)
        self.assertEqual(classify_power(x, bits(2.0), bits(1.0)).status, Status.PASS)

    def test_negative_power_positive_normal(self):
        x = bits(0.5)
        self.assertEqual(classify_power(x, bits(-3.0), bits(8.0)).status, Status.PASS)

    def test_fit_wrong_output_not_pass(self):
        bad = classify_fit(bits(10.0), bits(2.0), bits(500.0))
        self.assertNotEqual(bad.status, Status.PASS)


if __name__ == "__main__":
    unittest.main()
