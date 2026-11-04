"""Resource / reproducibility bounds."""
from __future__ import annotations

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_cond_accuracy.schema import (  # noqa: E402
    MAX_BYTES,
    MAX_POINTS,
    SchemaError,
    validate_holdout_document,
)


def _point():
    return {
        "mode": "power",
        "native_in_bits": 0x3F800000,
        "cpu_in_bits": 0x3F800000,
        "gpu_in_bits": 0x3F800000,
        "power_bits": 0x3F800000,
        "native_bits": 0x3F800000,
        "cpu_bits": 0x3F800000,
        "gpu_bits": 0x3F800000,
    }


class ResourceTests(unittest.TestCase):
    def test_point_budget(self):
        doc = {
            "schema": "spirula.primitive-holdout.v1",
            "contract": "primitive-contract-v1",
            "seed": 0x51EEDA12,
            "raw_capture_reported_seed": 1374603794,
            "protocol": "budget",
            "points": [_point()] * (MAX_POINTS + 1),
        }
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_byte_budget_arg(self):
        doc = {
            "schema": "spirula.primitive-holdout.v1",
            "contract": "primitive-contract-v1",
            "seed": 0x51EEDA12,
            "raw_capture_reported_seed": 1374603794,
            "protocol": "budget",
            "points": [_point()],
        }
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc, raw_bytes=MAX_BYTES + 1)

    def test_fixture_within_budget(self):
        path = ROOT / "fixtures" / "holdout-2560.json"
        self.assertLessEqual(path.stat().st_size, MAX_BYTES)
        self.assertLessEqual(2560, MAX_POINTS)


if __name__ == "__main__":
    unittest.main()
