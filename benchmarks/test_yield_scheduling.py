"""Negative controls on copies of #105's real events. Never change a capture."""
import json
from pathlib import Path
import sys
import unittest

import yield_scheduling as replay


def events(case):
    lines = (OUT / f"{case}1.log").read_text().splitlines()
    header, *rows, end = [json.loads(line) for line in lines if line.startswith("{")]
    return header, rows, end


class ReplayTests(unittest.TestCase):
    def test_fixed_and_fifo(self):
        first = replay.read(OUT, "fixed")
        replay.compare(first, replay.read(OUT, "fixed", 2))
        header, rows, end = events("fifo")
        replay.verify("fifo", header, rows, end)
        with self.assertRaisesRegex(ValueError, "wrong camera"):
            replay.verify("fixed", header | {"case": "fixed"}, rows, end)

    def test_counters_and_order(self):
        header, rows, end = events("fixed")
        for key in ("points", "degree", "camera", "step", "frame", "latest", "skipped", "pending", "yaw"):
            changed = rows.copy()
            changed[3] = rows[3] | {key: rows[3][key] + 1}
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify("fixed", header, changed, end)
            with self.subTest(compare=key), self.assertRaisesRegex(ValueError, "fixed replay 4"):
                replay.compare(rows, changed)

    def test_bad_evidence(self):
        header, rows, end = events("B")
        replay.verify("B", header, rows, end)
        for key, value in (("seed", 97), ("present", True), ("size", [32, 32]), ("lpips_loss_weight", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify("B", header | {key: value}, rows, end)
        index = next(i for i, row in enumerate(rows) if row["camera"])
        for key, value in (("input", 0), ("done", 0), ("camera", 0), ("latest", 0)):
            changed = rows.copy()
            changed[index] = rows[index] | {key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify("B", header, changed, end)
        with self.assertRaises(ValueError):
            replay.verify("B", header, rows[:index + 1] + rows[index + 2:], end)

    def test_no_resume(self):
        header, rows, _ = events("B")
        before = [r for r in rows if r["done"] < 50 * replay.S]
        last = before[-1]
        end = dict(frames=last["frame"], inputs=last["latest"], steps=last["step"], elapsed=70*replay.S)
        with self.assertRaises(ValueError):
            replay.verify("B", header, before, end)

    def test_recovery_requires_two_windows(self):
        def trace(rates, start):
            return [dict(done=(i+start)*replay.S + n + 1, begin=(i+start)*replay.S, step=i*10+n+1, camera=0)
                    for i, count in enumerate(rates) for n in range(count)]

        control = trace([10] * 60, 10)
        for rates, expected in (([8, 9, 11], 3), ([10, 8, 10], None), ([12, 12], None)):
            result = replay.recovery(trace(rates, 50), control)
            self.assertEqual(result["confirmation_s"], expected)


if __name__ == "__main__":
    OUT = Path(sys.argv.pop(1))
    unittest.main(verbosity=2)
