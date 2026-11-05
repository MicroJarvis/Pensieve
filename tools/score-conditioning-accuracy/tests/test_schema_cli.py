"""Strict schema, bounded load_holdout, and CLI exit semantics."""
from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_cond_accuracy.classify import Status, classify_point  # noqa: E402
from score_cond_accuracy.cli import main as cli_main  # noqa: E402
from score_cond_accuracy.report import (  # noqa: E402
    classify_holdout,
    full_report,
    load_holdout,
)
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

    def test_reject_infinity_json_constant(self):
        with self.assertRaises(SchemaError):
            loads_strict('{"a": Infinity}')

    def test_reject_duplicate_keys(self):
        with self.assertRaises(SchemaError):
            loads_strict('{"a": 1, "a": 2}')

    def test_reject_duplicate_keys_nested_in_points(self):
        with self.assertRaises(SchemaError):
            loads_strict('{"schema":"x","points":[{"mode":"power","mode":"fit"}]}')

    def test_bounded_read_before_full_parse(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "big.json"
            path.write_bytes(b"{" + b"a" * (MAX_BYTES + 10))
            with self.assertRaises(SchemaError):
                read_holdout_bytes(path)

    def test_load_holdout_rejects_oversize_before_whole_file_read(self):
        """load_holdout must bound the read to MAX_BYTES+1 — never slurping all."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "big.json"
            # Larger than budget; contents need not be valid JSON.
            oversize = MAX_BYTES + 250_000
            path.write_bytes(b"{" + b"x" * oversize)

            read_sizes: list[int] = []
            real_open = Path.open

            def counting_open(self, *args, **kwargs):  # noqa: ANN001
                handle = real_open(self, *args, **kwargs)
                orig_read = handle.read

                def counted_read(size: int | None = -1):
                    data = orig_read(size if size is not None else -1)
                    # Record the requested size when bounded.
                    if isinstance(size, int) and size >= 0:
                        read_sizes.append(size)
                    else:
                        read_sizes.append(len(data))
                    return data

                handle.read = counted_read  # type: ignore[method-assign]
                return handle

            with mock.patch.object(Path, "open", counting_open):
                with self.assertRaises(SchemaError) as ctx:
                    load_holdout(path)
            self.assertIn("byte budget", str(ctx.exception))
            self.assertTrue(read_sizes)
            self.assertLessEqual(max(read_sizes), MAX_BYTES + 1)
            # Prove we did not request a whole-file unbounded slurp as the
            # primary read of an oversize fixture.
            self.assertNotIn(oversize + 1, read_sizes)

    def test_classify_holdout_validates_raw_doc(self):
        with self.assertRaises(SchemaError):
            classify_holdout({"schema": "forged"})

    def test_unknown_root_field_rejected(self):
        doc = _minimal_doc([_power_point()])
        doc["forged_root"] = True
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_unknown_point_field_rejected(self):
        point = _power_point()
        point["rank"] = 7
        doc = _minimal_doc([point])
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def _cli(self, args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(args)
        return code, buf.getvalue()

    def test_cli_exit_0_on_all_pass(self):
        fixture = ROOT / "fixtures" / "holdout-2560.json"
        code, text = self._cli(["check-holdout", "--fixture", str(fixture)])
        self.assertEqual(code, 0)
        report = json.loads(text)
        self.assertTrue(report["ok"])
        self.assertTrue(report["schema_ok"])
        # Abs misses remain visible and are not waived.
        self.assertEqual(report["strict_abs_2e5"]["cpu_vs_native_misses"], 135)
        self.assertEqual(report["strict_abs_2e5"]["gpu_vs_native_misses"], 466)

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
            self.assertFalse(report["ok"])  # must not look like validated pass
            code, text = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 3)
            printed = json.loads(text)
            self.assertFalse(printed["ok"])
            self.assertTrue(printed["incomplete"])

    def test_cli_exit_3_on_mixed_pass_and_unclassified(self):
        points = [
            _power_point(),  # PASS
            {
                "mode": "power",
                "native_in_bits": 1,
                "cpu_in_bits": 1,
                "gpu_in_bits": 1,
                "power_bits": bits(2.0),
                "native_bits": bits(1.0),
                "cpu_bits": bits(1.0),
                "gpu_bits": bits(1.0),
            },
        ]
        doc = _minimal_doc(points)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mixed.json"
            path.write_text(json.dumps(doc))
            code, text = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 3)
            report = json.loads(text)
            self.assertTrue(report["incomplete"])
            self.assertFalse(report["ok"])

    def test_cli_exit_1_on_fail(self):
        point = _power_point(out=5.0)  # wrong square
        doc = _minimal_doc([point])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "f.json"
            path.write_text(json.dumps(doc))
            code, text = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 1)
            report = json.loads(text)
            self.assertFalse(report["ok"])

    def test_cli_exit_2_on_schema_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.json"
            path.write_text('{"schema":"nope"}')
            code, text = self._cli(["check-holdout", "--fixture", str(path)])
            self.assertEqual(code, 2)
            report = json.loads(text)
            self.assertFalse(report["ok"])
            self.assertFalse(report["schema_ok"])

    def test_wrong_seed_rejected(self):
        doc = _minimal_doc([_power_point()])
        doc["seed"] = 1374603794  # mislabel must not be used as actual seed
        with self.assertRaises(SchemaError):
            validate_holdout_document(doc)

    def test_missing_raw_capture_reported_seed_rejected(self):
        doc = _minimal_doc([_power_point()])
        del doc["raw_capture_reported_seed"]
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

    def test_power_bits_required_human_power_alone_rejected(self):
        point = _power_point()
        del point["power_bits"]
        point["power"] = 2.0
        with self.assertRaises(SchemaError):
            validate_holdout_document(_minimal_doc([point]))


if __name__ == "__main__":
    unittest.main()
