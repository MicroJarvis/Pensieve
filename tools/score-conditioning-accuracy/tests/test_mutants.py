"""Counterexamples that must not be classified away as PASS."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_cond_accuracy.classify import (  # noqa: E402
    Status,
    classify_fit,
    classify_point,
    classify_power,
)
from score_cond_accuracy.report import full_report  # noqa: E402
from score_cond_accuracy.schema import SchemaError, validate_holdout_document  # noqa: E402


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _base_point(**overrides):
    x = bits(2.0)
    p = {
        "mode": "power",
        "native_in_bits": x,
        "cpu_in_bits": x,
        "gpu_in_bits": x,
        "power_bits": bits(2.0),
        "native_bits": bits(4.0),
        "cpu_bits": bits(4.0),
        "gpu_bits": bits(4.0),
    }
    p.update(overrides)
    return p


class MutantTests(unittest.TestCase):
    def test_wrong_primitive_value_rejected(self):
        x = bits(2.0)
        self.assertEqual(classify_power(x, bits(2.0), bits(4.0)).status, Status.PASS)
        self.assertNotEqual(
            classify_power(x, bits(2.0), bits(4.0 * 1.01)).status, Status.PASS
        )

    def test_zero_outputs_not_pass_for_normal_square(self):
        self.assertNotEqual(
            classify_power(bits(2.0), bits(2.0), 0).status, Status.PASS
        )

    def test_preprimitive_input_divergence_fails_before_envelope(self):
        # 1ULP-adjacent wrong base can still sit in a wide power=2 envelope;
        # hard input equality across backends must FAIL first.
        x = bits(2.0)
        x_adj = x + 1
        point = _base_point(cpu_in_bits=x_adj, native_bits=bits(4.0), cpu_bits=bits(4.0))
        v = classify_point(point, "cpu")
        self.assertEqual(v.status, Status.FAIL)
        self.assertIn("preprimitive", v.reason)

    def test_power1_input_mutation_fails(self):
        x = bits(3.0)
        point = _base_point(
            power_bits=bits(1.0),
            native_in_bits=x,
            cpu_in_bits=x,
            gpu_in_bits=x,
            native_bits=bits(4.0),
            cpu_bits=bits(4.0),
            gpu_bits=bits(4.0),
        )
        self.assertEqual(classify_point(point, "native").status, Status.FAIL)

    def test_wrong_fit_output_not_pass(self):
        v = classify_fit(bits(10.0), bits(2.0), bits(1e20))
        self.assertNotEqual(v.status, Status.PASS)

    def test_unknown_point_fields_rejected(self):
        doc = {
            "schema": "spirula.primitive-holdout.v1",
            "contract": "primitive-contract-v1",
            "seed": 0x51EEDA12,
            "raw_capture_reported_seed": 1374603794,
            "protocol": "mutant",
            "points": [_base_point(extra=1)],
        }
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_unknown_root_fields_rejected(self):
        doc = {
            "schema": "spirula.primitive-holdout.v1",
            "contract": "primitive-contract-v1",
            "seed": 0x51EEDA12,
            "raw_capture_reported_seed": 1374603794,
            "protocol": "mutant",
            "points": [_base_point()],
            "forged": True,
        }
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_mode_branch_mutation_rejected_by_schema(self):
        p = _base_point()
        p["mode"] = "quantile"
        doc = {
            "schema": "spirula.primitive-holdout.v1",
            "contract": "primitive-contract-v1",
            "seed": 0x51EEDA12,
            "raw_capture_reported_seed": 1374603794,
            "protocol": "mutant",
            "points": [p],
        }
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_missing_fields_rejected(self):
        with self.assertRaises(SchemaError):
            validate_holdout_document({"schema": "spirula.primitive-holdout.v1"})

    def test_nonfinite_bits_rejected(self):
        doc = {
            "schema": "spirula.primitive-holdout.v1",
            "contract": "primitive-contract-v1",
            "seed": 0x51EEDA12,
            "raw_capture_reported_seed": 1374603794,
            "protocol": "mutant",
            "points": [_base_point(native_bits=0x7FC00000)],
        }
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_mutated_holdout_file_fails_checker(self):
        src = json.loads((ROOT / "fixtures" / "holdout-2560.json").read_text())
        for p in src["points"]:
            if p["mode"] == "power" and p["power_bits"] == bits(2.0):
                x = struct.unpack("<f", struct.pack("<I", p["native_bits"]))[0]
                mutant = bits(x * 1.01)
                p["native_bits"] = mutant
                p["cpu_bits"] = mutant
                p["gpu_bits"] = mutant
                break
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mut.json"
            path.write_text(json.dumps(src))
            report = full_report(path)
            self.assertTrue(report["schema_ok"])
            self.assertGreater(report["primitive"]["classifications_total"].get("FAIL", 0), 0)


if __name__ == "__main__":
    unittest.main()
