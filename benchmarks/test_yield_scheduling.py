"""Negative controls on copies of #105's real events. Never change a capture."""
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yield_scheduling as replay


def events(case):
    lines = (OUT / f"{case}1.log").read_text().splitlines()
    header, *rows, end = [json.loads(line) for line in lines if line.lstrip().startswith("{")]
    return header, rows, end


class ReplayTests(unittest.TestCase):
    def test_fixed_and_fifo(self):
        _, first = replay.read(OUT, "fixed")
        _, second = replay.read(OUT, "fixed", 2)
        replay.compare(first, second)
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

    def test_integer_types(self):
        header, rows, end = events("fixed")
        for key in "frame camera latest skipped pending step visible degree points".split():
            i = next((i for i, row in enumerate(rows) if row[key] in (0, 1)), 0)
            for value in (bool(rows[i][key]), float(rows[i][key])):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    changed = rows.copy()
                    changed[i] = rows[i] | {key: value}
                    replay.verify("fixed", header, changed, end)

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
        shortened = [r for r in rows if r["done"] < 69_300_000_000]
        with self.assertRaisesRegex(ValueError, "missing tail"):
            replay.verify("B", header, shortened, end | {"steps": shortened[-1]["step"]})

    def test_recovery_evidence(self):
        header, rows, end = events("B")
        index = next(i for i, r in enumerate(rows) if r["begin"] >= 50*replay.S and not r["camera"])
        for value in (False, True, None, float("nan"), float("inf")):
            changed = rows.copy()
            changed[index] = rows[index] | {"loss": value}
            with self.subTest(loss=value), self.assertRaises(ValueError):
                replay.verify("B", header, changed, end)
        with self.assertRaisesRegex(ValueError, "no training progress"):
            replay.verify("B", header, rows[:index] + [r | {"loss": 0.0} for r in rows[index:]], end)
        changed = rows.copy()
        changed[index] = rows[index] | {"done": rows[index + 1]["begin"]}
        with self.assertRaisesRegex(ValueError, "time"):
            replay.verify("B", header, changed, end)
        with self.assertRaises(ValueError):
            replay.verify("B", header, rows, end | {"elapsed": 10**15})

    def assert_rejected(self, folder, reason):
        # Select a leaf test so a regression in suite preflight cannot recursively run this test.
        for command in ([replay.__file__, "--verify", folder], [__file__, folder, "ReplayTests.test_fixed_and_fifo"]):
            with self.subTest(command=command[0]):
                result = subprocess.run([sys.executable, "-B", *command], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("\nOK", result.stderr)
                self.assertFalse((folder / "results.json").exists())

    def test_capture_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(OUT / "sources.log", folder / "sources.log")
            for case, count in replay.REPEATS.items():
                for i in range(1, count + 1):
                    name = f"{case}{i}.log"
                    shutil.copyfile(OUT / name, folder / name)

            def reject(changes, reason):
                for name, text in changes.items():
                    (folder / name).write_text(text)
                self.assert_rejected(folder, reason)
                for name in changes:
                    shutil.copyfile(OUT / name, folder / name)

            original = (OUT / "fixed1.log").read_text()
            duplicate = original.replace('"step":1,', '"step":true,"step":1,', 1)
            self.assertNotEqual(original, duplicate)
            reject({"fixed1.log": duplicate}, "duplicate key")
            for case, count in replay.REPEATS.items():
                for i, j in combinations(range(1, count + 1), 2):
                    with self.subTest(case=case, pair=(i, j)):
                        reject({f"{case}{j}.log": (OUT / f"{case}{i}.log").read_text()},
                               f"duplicate timing: {case}{i} and {case}{j}")
            reject({f"{case}3.log": (OUT / f"{case}2.log").read_text() for case in "ABC"}, "duplicate timing")
            lines = (OUT / "fixed1.log").read_text().splitlines()
            for i, line in enumerate(lines):
                if line.lstrip().startswith("{"):
                    data = json.loads(line)
                    if "adapter" in data:
                        data["note"] = "other process"
                    lines[i] = "  " + json.dumps(dict(reversed(data.items()))) + "  "
            reject({"fixed2.log": "\n".join(lines)}, "duplicate timing")
            lines = (OUT / "B1.log").read_text().splitlines()
            reject({"B1.log": "\n".join(line for line in lines if not line.startswith("test result:"))},
                   "incomplete Metal test")
            index = next(i for i, line in enumerate(lines) if line.lstrip().startswith("{"))
            lines[index] = json.dumps(json.loads(lines[index]) | {"adapter": "other adapter"})
            reject({"B1.log": "\n".join(lines)}, "header does not match GPU adapter")
            (folder / "cpu.log").write_text("machdep.cpu.brand_string: other machine\n")
            self.assert_rejected(folder, "inconsistent capture hardware")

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
    replay.summarize(OUT)
    unittest.main(verbosity=2)
