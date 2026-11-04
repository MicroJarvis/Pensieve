"""Strict schema, bounded read, and CLI exit semantics."""
from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_cond_accuracy.classify import Status, classify_point  # noqa: E402
from score_cond_accuracy.cli import main as cli_main  # noqa: E402
from score_cond_accuracy.report import classify_holdout, full_report  # noqa: E402
from score_cond_accuracy.schema import (  # noqa: E402
    FROZEN_WGSL_ACCURACY_URL,
    FROZEN_WGSL_SNAPSHOT_SHA256,
    MAX_BYTES,
    SchemaError,
    loads_strict,
    read_holdout_bytes,
    validate_holdout_document,
)


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _minimal_doc(points):
    return {
        "schema": "spirula.primitive-holdout.v1",
        "contract": "primitive-contract-v1",
        "seed": 0x51EEDA12,
        "raw_capture_reported_seed": 1374603794,
        "protocol": "test",
        "points": points,
    }


def _power_point(x=2.0, power=2.0, out=4.0):
    xb = bits(x)
    return {
        "mode": "power",
        "native_in_bits": xb,
        "cpu_in_bits": xb,
        "gpu_in_bits": xb,
        "power_bits": bits(power),
        "native_bits": bits(out),
        "cpu_bits": bits(out),
        "gpu_bits": bits(out),
    }


class SchemaCliTests(unittest.TestCase):
    def test_reject_nan_json_constant(self):
        with self.assertRaises(SchemaError):
            loads_strict('{"a": NaN}')

    def test_reject_duplicate_keys(self):
        with self.assertRaises(SchemaError):
            loads_strict('{"a": 1, "a": 2}')

    def test_bounded_read_before_full_parse(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "big.json"
            path.write_bytes(b"{" + b"a" * (MAX_BYTES + 10))
            with self.assertRaises(SchemaError):
                read_holdout_bytes(path)

    def test_classify_holdout_validates_raw_doc(self):
        with self.assertRaises(SchemaError):
            classify_holdout({"schema": "forged"})

    def _cli(self, args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            return cli_main(args)

    def test_cli_exit_0_on_all_pass(self):
        fixture = ROOT / "fixtures" / "holdout-2560.json"
        code = self._cli(["check-holdout", "--fixture", str(fixture)])
        self.assertEqual(code, 0)

    def test_cli_exit_3_when_all_unclassified(self):
        # Subnormal bases → UNCLASSIFIED for all backends.
        x = 1  # subnormal bits
        point = {
            "mode": "power",
            "native_in_bits": x,
            "cpu_in_bits": x,
            "gpu_in_bits": x,
            "power_bits": bits(2.0),
            "native_bits": bits(1.0),
            "cpu_bits": bits(1.0),
            "gpu_bits": bits(1.0),
        }
        doc = _minimal_doc([point])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "u.json"
            path.write_text(json.dumps(doc))
            report = full_report(path)
            self.assertTrue(report["schema_ok"])
            self.assertTrue(report["incomplete"])
            self.assertFalse(report["all_classified_pass"])
            code = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 3)

    def test_cli_exit_1_on_fail(self):
        point = _power_point(out=5.0)  # wrong square
        doc = _minimal_doc([point])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "f.json"
            path.write_text(json.dumps(doc))
            code = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 1)

    def test_cli_exit_2_on_schema_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.json"
            path.write_text('{"schema":"nope"}')
            code = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 2)

    def test_wrong_seed_rejected(self):
        doc = _minimal_doc([_power_point()])
        doc["seed"] = 1374603794  # mislabel must not be used as actual seed
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_seed_hex_must_match_actual_seed(self):
        doc = _minimal_doc([_power_point()])
        doc["seed_hex"] = "0xdeadbeef"
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)
        doc["seed_hex"] = "0x51eeda12"
        validate_holdout_document(doc)

    def test_protocol_null_rejected(self):
        doc = _minimal_doc([_power_point()])
        doc["protocol"] = None
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)
        doc["protocol"] = "   "
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_malformed_wgsl_hash_rejected(self):
        doc = _minimal_doc([_power_point()])
        doc["wgsl_accuracy_url"] = FROZEN_WGSL_ACCURACY_URL
        doc["wgsl_snapshot_sha256"] = "deadbeef"
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)
        doc["wgsl_snapshot_sha256"] = FROZEN_WGSL_SNAPSHOT_SHA256
        validate_holdout_document(doc)
        # One without the other is also rejected.
        del doc["wgsl_snapshot_sha256"]
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_direct_classify_point_unknown_field_rejects(self):
        point = _power_point()
        point["extra"] = 1
        v = classify_point(point, "native")
        self.assertEqual(v.status, Status.REJECT)
        self.assertIn("unknown fields", v.reason)


if __name__ == "__main__":
    unittest.main()
