"""No GUI required. Artificial clips and pressure mutations stay in temporary storage."""
import argparse
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import verdict as v


class Units(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_window_clock(self):
        head = dict(nonce=999, pid=41, run="unit")
        config = head | dict(window=33, display=4, refresh=60, maximum=60, numer=125, denom=3)
        base = v.S
        stamps = [base-1000] + [base+n*500*v.MS for n in range(141)] + [base+70*v.S+1000]
        ops = [0, *range(1, 142), v.END]
        frames = [dict(index=i, op=op, status=0, ticks=t*3//125, host=t)
                  for i, (op, t) in enumerate(zip(ops, stamps, strict=True))]
        # Every second event is a HUD repaint of the previous attachment.
        rows = [dict(frame=(op+1)//2) for op in ops[1:-1]]
        painted = {op: t-10 for op, t in zip(ops, stamps, strict=True)}

        def check(events):
            trace = [config, *events, dict(frames=len(events), end=stamps[-1])]
            (self.folder / "screen.jsonl").write_text("".join(json.dumps(r)+"\n" for r in trace))
            return v.screen(self.folder, head, dict(start=base), rows, painted)[2]

        self.assertEqual(check(frames), {i+1: i*v.S for i in range(71)})
        for key, value in [("host", False), ("ticks", 1), ("op", True), ("index", True),
                           ("status", False), ("index", 1.), ("status", None)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                check([frames[0], frames[1] | {key: value}, *frames[2:]])
        with self.assertRaisesRegex(ValueError, "missing screen interval"):
            check([f | dict(index=i) for i, f in enumerate([frames[0], *frames[40:]])])

    def test_marker_movie(self):
        clip = self.folder / "marker.mp4"
        events = []
        data = bytearray()
        for i, op in enumerate([0, 1, 1, 3, 128, v.END]):
            code = 0xa5 << 56 | 999 << 24 | op
            line = bytes(96) + b"".join(bytes([255*int(bit)])*12 for bit in f"{code:064b}") + bytes(96)
            data.extend(line*20)
            for y in range(20, 540):
                data.extend(bytes(240) + bytes([50+y//8])*480 + bytes(240))
            events.append(dict(host=(i+1)*50*v.MS, op=op))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-s", "960x540", "-r", "20", "-i", "-", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-bf", "0", clip], input=data, check=True)
        rows = [dict(camera=0)] * 128
        v.movie(clip, 999, events, rows, "C")
        with self.assertRaisesRegex(ValueError, "missing viewport motion"):
            v.movie(clip, 999, events, rows, "B")
        for nonce, records in [(888, events), (999, events[:-1]),
                               (999, [events[0], events[1] | dict(op=2), *events[2:]]),
                               (999, [events[0], events[1] | dict(host=123), *events[2:]])]:
            with self.assertRaises(ValueError):
                v.movie(clip, nonce, records, rows, "C")

    def test_pressure_archive(self):
        if not pressure_dir:
            self.skipTest("specify --pressure <directory> for the independent GPU trace")
        actual = v.pressure(pressure_dir, windows)
        self.assertEqual(actual, v.loads((pressure_dir / "results.json").read_bytes()))
        for file in v.PLATFORM:
            dest = self.folder / file
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(pressure_dir / file, dest)
        manifest = v.loads((pressure_dir / "pressure-manifest.json").read_bytes())
        lines = (pressure_dir / "D.log").read_bytes().splitlines(keepends=True)

        def reject(data, reason=b"", *, paired_only=False):
            path = self.folder / "D.log"
            path.write_bytes(data)
            manifest["files"]["D.log"] = v.sha(path)
            (self.folder / "pressure-manifest.json").write_text(json.dumps(manifest))
            commands = [] if paired_only else [[v.__file__, "--pressure", "--verify", self.folder]]
            if windows and reason:
                commands.append([v.ROOT / "tools/recheck_p0.py", windows, self.folder])
            for command in commands:
                proc = subprocess.run([sys.executable, "-B", *command], capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(proc.stdout, b"")
                self.assertIn(reason, proc.stderr)
                self.assertFalse((self.folder / "results.json").exists())

        for key, value in [("baseline", False), ("sample", False), ("step", True), ("frame", 0.),
                           ("pending", False), ("telemetry", 1), ("pool", [True, 1]),
                           ("loss", None), ("added", "11085"), ("released", False), ("truncate", None)]:
            with self.subTest(key=key, value=value):
                if key == "truncate":
                    reject(b"".join(lines[:-1]))
                else:
                    i = next(i for i, line in enumerate(lines) if f'"{key}"'.encode() in line)
                    change = json.dumps(v.loads(lines[i]) | {key: value}).encode()+b"\n"
                    reject(b"".join([*lines[:i], change, *lines[i+1:]]))

        original = b"".join(lines)
        reject(b"".join(s for s in lines if b"binding=" not in s), b"device log identity or binding")
        reject(b"".join(s for s in lines if not s.startswith(b"device=")), b"device log identity or binding")
        reject(re.sub(rb"binding=0x[0-9a-f]+", b"binding=0x0", original), b"invalid GPU registration")
        reject(re.sub(rb"queue=[0-9a-f]+", b"queue=1", original, count=1), b"GPU binding mismatch")
        reject(original.replace(b"Existing(0)", b"Existing(1)"), b"invalid Existing service")
        reject(original.replace(b"index_id: 0", b"index_id: 1"), b"invalid Existing service")
        reject(original.replace(b"backend: Metal", b"backend: Vulkan"), b"adapter mismatch")
        header = v.loads(lines[3])

        def mutate(field, changes):
            return b"".join(json.dumps(v.loads(s) | changes).encode()+b"\n"
                            if s.startswith(b"{") and field in v.loads(s) else s for s in lines)

        reject(mutate("registry", dict(registry=0)), b"invalid Metal registry")
        reject(mutate("step", dict(loss=0.)), b"pressure training")
        reject(mutate("step", dict(loss=0.25)), b"no pressure training progress")
        for added in (0, 100):
            reject(mutate("added", dict(added=added, pruned=added, points=1_000_000, visible=999_999)),
                   b"pressure refine")
        if windows:
            reject(mutate("registry", dict(registry=header["registry"]+1)),
                   b"pressure device mismatch", paired_only=True)
            old = v.check_host(pressure_dir)
            for name in ("training/verdict.sha256", "training/isolation.log"):
                path = self.folder / name
                path.write_text(path.read_text().replace(old, "1"*64))
                manifest["files"][name] = v.sha(path)
            reject(original, b"different verdict binaries", paired_only=True)


pressure_dir = windows = None
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pressure", type=Path)
    parser.add_argument("--windows", type=Path)
    args = parser.parse_args()
    pressure_dir, windows = args.pressure, args.windows
    unittest.main(argv=[sys.argv[0]], verbosity=2)
