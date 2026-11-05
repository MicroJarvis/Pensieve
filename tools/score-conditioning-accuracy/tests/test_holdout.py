"""Holdout 2560-point classification + dual abs report + LCG seed correction."""
from __future__ import annotations

import hashlib
import json
import struct
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_cond_accuracy.report import full_report, load_holdout  # noqa: E402


def _lgc_inputs(seed: int):
    s = seed & 0xFFFFFFFF

    def nxt():
        nonlocal s
        s = (1664525 * s + 1013904223) & 0xFFFFFFFF
        return s

    rows = []
    powers = [-3, -2, -0.5, 0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 8, 16]
    for power in powers:
        for _ in range(128):
            a, b = nxt(), nxt()
            rows.append(("power", power, ((121 + a % 13) << 23) | (b & 0x7FFFFF), None))
    for _batch in range(4):
        for i in range(128):
            a, b, c, d = nxt(), nxt(), nxt(), nxt()
            fit = 0 if i % 3 == 0 else (((67 + c % 121) << 23) | (d & 0x7FFFFF))
            rows.append(("fit", None, ((67 + a % 121) << 23) | (b & 0x7FFFFF), fit))
    return rows


class HoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = ROOT / "fixtures" / "holdout-2560.json"
        cls.prov = ROOT / "fixtures" / "holdout.provenance.json"

    def test_provenance_hash_matches(self):
        prov = json.loads(self.prov.read_text())
        actual = hashlib.sha256(self.fixture.read_bytes()).hexdigest()
        self.assertEqual(actual, prov["holdout_sha256"])
        text = self.prov.read_text()
        self.assertNotIn("/private/tmp", text)
        self.assertNotIn("/Users/", text)
        self.assertEqual(prov["seed"], 0x51EEDA12)
        self.assertEqual(prov["raw_capture_reported_seed"], 1374603794)

    def test_seed_metadata_correction_and_lcg_replay(self):
        doc = load_holdout(self.fixture)
        self.assertEqual(doc["seed"], 0x51EEDA12)
        self.assertEqual(doc["raw_capture_reported_seed"], 1374603794)
        replay = _lgc_inputs(0x51EEDA12)
        self.assertEqual(len(replay), len(doc["points"]))
        for (mode, power, x, fit), point in zip(replay, doc["points"]):
            self.assertEqual(point["native_in_bits"], x)
            self.assertEqual(point["cpu_in_bits"], x)
            self.assertEqual(point["gpu_in_bits"], x)
            if mode == "power":
                pb = struct.unpack("<I", struct.pack("<f", float(power)))[0]
                self.assertEqual(point["power_bits"], pb)
            else:
                self.assertEqual(point["fit_bits"], fit)
        # Mislabel seed must not reproduce the arrays.
        bad = _lgc_inputs(1374603794)
        self.assertNotEqual(bad[0][2], doc["points"][0]["native_in_bits"])

    def test_full_report_dual_abs_and_all_pass(self):
        report = full_report(self.fixture)
        self.assertTrue(report["schema_ok"])
        self.assertTrue(report["all_classified_pass"])
        self.assertFalse(report["incomplete"])
        self.assertTrue(report["ok"])  # primitive classifications all PASS
        self.assertEqual(report["seed"], 0x51EEDA12)
        self.assertEqual(report["raw_capture_reported_seed"], 1374603794)
        totals = report["primitive"]["classifications_total"]
        self.assertEqual(totals.get("FAIL", 0), 0)
        self.assertEqual(totals.get("REJECT", 0), 0)
        self.assertEqual(totals.get("UNCLASSIFIED", 0), 0)
        self.assertEqual(sum(totals.values()), 2560 * 3)
        self.assertEqual(report["strict_abs_2e5"]["threshold"], 2e-5)
        # Fixed abs evidence retained (not waived). Contract incomplete while
        # these remain — ok/PASS does not clear them.
        self.assertEqual(report["strict_abs_2e5"]["cpu_vs_native_misses"], 135)
        self.assertEqual(report["strict_abs_2e5"]["gpu_vs_native_misses"], 466)
        self.assertIn("not product parity", report["historical_absolute_gate_note"])


if __name__ == "__main__":
    unittest.main()
