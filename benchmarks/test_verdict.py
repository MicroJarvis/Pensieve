"""Recheck the real nine-run archive, then corrupt local copies, including re-sealed cases."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import verdict as v


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        for name in [*v.PLATFORM, "manifest.json", *(f"{n}/{f}" for n in v.ORDER for f in v.FILES)]:
            dest = cls.folder / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(OUT / name, dest)

    def reject(self, changes, *, reseal=True, reason="", paired=False):
        # Exercise the public command. It may not emit partial results for earlier rounds.
        manifest = v.loads((OUT / "manifest.json").read_bytes())
        try:
            for name, data in changes.items():
                path = self.folder / name
                if isinstance(data, Path):
                    shutil.copyfile(data, path)
                else:
                    path.write_bytes(data)
                run, file = name.split("/")
                if reseal:
                    manifest["runs"][run]["files"][file] = v.sha(path)
            (self.folder / "manifest.json").write_text(json.dumps(manifest))
            command = [v.__file__, "--verify", self.folder]
            if paired and pressure_dir:
                command = [v.ROOT / "tools/recheck_p0.py", self.folder, pressure_dir]
            proc = subprocess.run([sys.executable, "-B", *command],
                                  capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "")
            self.assertIn(reason, proc.stderr)
            self.assertNotIn("median", proc.stdout)
            self.assertFalse((self.folder / "results.json").exists())
        finally:
            for name in [*changes, "manifest.json"]:
                shutil.copyfile(OUT / name, self.folder / name)

    def test_copy(self):
        for file in ("device.log", "raw.jsonl", "screen.jsonl", "window.mp4"):
            with self.subTest(file=file):
                self.reject({f"A2/{file}": (OUT / "A1" / file).read_bytes()})
        self.reject({f"{case}2/{file}": (OUT / f"{case}1" / file).read_bytes()
                     for case in "ABC" for file in v.FILES})
        # A remux can invalidate a file hash without changing a single marker.
        source = OUT / "A2/window.mp4"
        frames = list(v.read(OUT / "A2/screen.jsonl"))[1:-1]
        nonce = v.loads((OUT / "manifest.json").read_bytes())["runs"]["A1"]["nonce"]
        with self.assertRaisesRegex(ValueError, "movie identity"):
            v.movie(source, nonce, frames, v.process(OUT / "A2", "A2")[2], "A")

    def test_viewport(self):
        # Retain original PTS, HUD and changing operation markers except in the
        # all-black control. Freeze just the sheet, including a drag-only case.
        freeze = ("[0:v]split=2[orig][still];[still]trim=end_frame=1,crop=960:484:0:56[view];"
                  "[orig][view]overlay=0:56:repeatlast=1")
        for name, effect, reason in (
                ("A1", "drawbox=color=black:t=fill", "movie identity"),
                ("A1", "drawbox=y=56:w=iw:h=ih-56:color=black:t=fill", "invalid viewport content"),
                ("A1", freeze, "viewport pose mismatch"),
                ("A1", freeze + ",noise=alls=5:allf=t", "viewport pose mismatch"),
                ("B1", freeze + ":enable='between(t,20.2,50)'", "viewport pose mismatch")):
            with self.subTest(name=name, effect=effect):
                source = f"{name}/window.mp4"
                dest = self.folder / "control.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-i", OUT / source, "-filter_complex", effect,
                                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-bf", "0",
                                "-enc_time_base", "demux", "-fps_mode", "passthrough", "-y", dest], check=True)
                self.reject({source: dest}, reason=reason, paired=True)

    def test_truncation(self):
        for file in ("raw.jsonl", "screen.jsonl", "window.mp4"):
            data = (OUT / "A1" / file).read_bytes()
            with self.subTest(file=file):
                self.reject({f"A1/{file}": data[:len(data)//2]})
        self.reject({"B3/screen.jsonl": b""}, reseal=False, reason="B3 file digest")
        for file in ("raw.jsonl", "screen.jsonl"):
            path = f"A1/{file}"
            lines = (OUT / path).read_bytes().splitlines(keepends=True)
            self.reject({path: b"".join(lines[:-1])})

    def test_row_types_and_time(self):
        for path, cases in (
            ("A1/raw.jsonl", [("begin", False), ("frame", True), ("step", False), ("camera", True),
                              ("visible", True), ("points", 1e6), ("pending", 0.0), ("yaw", "0"),
                              ("sample", False), ("offscreen", 0), ("latency", True), ("released", False)]),
            ("B1/raw.jsonl", [("loss", True), ("loss", None), ("step", 1.0), ("telemetry", 1)]),
            ("A1/screen.jsonl", [("index", False), ("op", False), ("status", False), ("ticks", -1),
                                 ("host", 1), ("window", None), ("nonce", "1")]),
        ):
            lines = (OUT / path).read_bytes().splitlines(keepends=True)
            for key, value in cases:
                with self.subTest(path=path, key=key, value=value):
                    i = next(i for i, line in enumerate(lines) if f'"{key}"'.encode() in line)
                    row = v.loads(lines[i])
                    edited = json.dumps(row | {key: value}).encode() + b"\n"
                    self.reject({path: b"".join(lines[:i] + [edited] + lines[i+1:])})

    def test_interior_deletion(self):
        for file, field in (("raw.jsonl", "sample"), ("raw.jsonl", "begin"),
                            ("raw.jsonl", "complete"), ("screen.jsonl", "index")):
            path = f"A1/{file}"
            lines = (OUT / path).read_bytes().splitlines(keepends=True)
            i = next(i for i, line in enumerate(lines) if i > 100 and f'"{field}"'.encode() in line)
            del lines[i]
            self.reject({path: b"".join(lines)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--pressure", type=Path)
    args, other = parser.parse_known_args()
    OUT, pressure_dir = args.windows, args.pressure
    v.summarize(OUT)
    unittest.main(argv=[sys.argv[0], *other], verbosity=2)
