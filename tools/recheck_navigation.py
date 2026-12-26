"""Replay #115 on Apple Silicon. No Git metadata or previous build required."""
import json
import math
from pathlib import Path
import re
import sys
import tempfile

from check_admission import ROOT, TARGET
from check_deps import require
from recheck_viewport import executable, run


def passed(log, case):
    prefix = f"test navigation::tests::navigation_{case} ... "
    require(log.count("\n" + prefix) == 1, f"missing or duplicate test {case}")
    body, end, _ = log.split("\n" + prefix)[1].partition("\nok\n")
    require(end and "\ntest " not in body and "ignored" not in body, f"test did not pass: {case}")
    return body.splitlines()


def matrix(raw):
    m = json.loads(raw)
    require(isinstance(m, list) and len(m) == 4 and all(
        isinstance(row, list) and len(row) == 4 and
        all(type(x) in (int, float) and math.isfinite(x) for x in row) for row in m
    ), "expected a finite 4x4 matrix")
    return [x for row in m for x in row]


def check_trace(log):
    rows = passed(log, "dpi_trace")
    require(len(rows) == log.count(" dpi=") == 45, "expected 15 stages on three DPI tracks")
    # Analytic camera-space offsets from the fixture center, orbit radius and
    # camera travel. Check both printed matrices, even if corrupted identically.
    c = math.sqrt(3) / 2
    stages = [
        ("fit", 0, 0, 8, 8), ("orbit", 0, 0, 8, 8), ("pan", 1, -.5, 8, 8),
        ("zoom", 1, -.5, 4, 4), ("reverse-zoom", 1, -.5, 8, 8),
        ("pinch", 1, -.5, 4, 4), ("scale", 1, -.5, 4, 4), ("W", 1, -.5, 3.75, 4),
        ("hold", 1, -.5, 3.5, 4), ("D", .75, -.5, 3.5, 4), ("S", .75, -.5, 3.75, 4),
        ("A", 1, -.5, 3.75, 4), ("release", 1, -.5, 3.75, 4),
        ("focus", 0, 0, 8, 8), ("reset", 0, 0, 8, 8),
    ]
    for i, (name, x, y, z, distance) in enumerate(stages):
        view = [0, 0, -1, 3+x, -.5, c, 0, 1+c+y, c, .5, 0, .5-2*c+z, 0, 0, 0, 1]
        if name in ("fit", "reset"):
            view = [1, 0, 0, -2, 0, 1, 0, 1, 0, 0, 1, 5, 0, 0, 0, 1]
        far = distance + 8 + math.hypot(x, y, z-distance)
        q = far / (far-distance/4)
        projection = [1, 0, 0, 0, 0, -2, 0, 0, 0, 0, q, -q*distance/4, 0, 0, 1, 0]
        tracks = [view + projection]
        for j, dpi in enumerate((1, 2, 2-i % 2)):
            match = re.fullmatch(
                rf"{name} dpi={dpi} view=(.+?) expected=(.+?) projection=(.+?) expected=(.+)",
                rows[3*i+j])
            require(match, f"wrong stage or DPI: {name} track {j}")
            v, ev, p, ep = map(matrix, match.groups())
            tracks.extend((v + p, ev + ep))
        require(all(max(values)-min(values) < 1e-12 for values in zip(*tracks, strict=True)),
                f"inconsistent view or projection at {name}")


def check_interruptions_and_bounds(log):
    events = passed(log, "interruptions_require_new_input")
    expected = ["false events=[]", "true events=[WindowFocused(false), WindowFocused(true)]",
                "true events=[PointerGone]", "true events=[PointerMoved([0.0 0.0])]",
                "true events=[Key { key: Escape,", "true events=[Key { key: W,"]
    require(len(events) == len(expected) and all(
        event.startswith("interrupt focused=" + prefix) for event, prefix in zip(events, expected)
    ) and "pressed: false" in events[-1] and "button: Primary, pressed: false" in events[-1],
            "missing interruption or release")
    rows = passed(log, "empty_and_extreme_distance_recover")
    require(len(rows) == 12, "missing extreme-distance probes")
    for i, row in enumerate(rows):
        match = re.fullmatch(r"bounds=(.+) near=(\S+) far=(\S+) det=(\S+) projection_det=(\S+)", row)
        require(match and match[1].startswith(("None", "Some((DVec3(1.", "Some((DVec3(-1.")[i//4]),
                "wrong bounds case")
        n, f, v, p = map(float, match.groups()[1:])
        require(0 < n < f < math.inf and abs(v-1) < 1e-12 and 1e-8 < abs(p) < math.inf,
                "invalid clipping range or determinant")


def check_frames(log, mode="navigation"):
    marker = f"PASS viewport {mode}"
    require("backend: Metal" in log and log.splitlines()[-1] == marker
            and log.count(marker) == 1, "missing Metal completion")
    lines = log.splitlines()
    comparisons = [line for line in lines if line.startswith("compare size=")]
    require(len(comparisons) == 9, "missing per-frame pixels")
    for i, line in enumerate(comparisons):
        size = "420x224 pixels=94080" if i < 3 else "537x295 pixels=158415"
        visible = "false" if i == 1 else "true"
        require(re.fullmatch(rf"compare size={size} visible={visible} axes=false "
                             r"max_abs=\[[0-2], [0-2], [0-2], [0-2]\] tolerance=2", line),
                f"invalid pixel comparison {i}")
    frames = [i for i, line in enumerate(lines) if line.startswith("navigation frame=")]
    require(len(frames) == 4, "missing navigation frame")
    changes = []
    for index, frame in zip(frames, (4, 5, 5, 6)):
        reverse = "true" if frame == 5 else "false"
        match = re.fullmatch(rf"navigation frame={frame} reverse={reverse} changed=(0|[1-9]\d*)",
                             lines[index])
        require(match and lines[index-1] == comparisons[5+len(changes)], "wrong frame or pixels")
        changes.append(int(match[1]))
    require(changes == [0, changes[1], changes[1], 0] and 1000 < changes[1] <= 158415,
            "invalid reversal or recovery")


def check_input(log):
    rows = [line for line in log.splitlines() if line.startswith("input scale=")]
    steps = [("start", 0, 4), ("drag", 0, 3.75), ("loss", 0, 3.75), ("regain", 0, 3.75),
             ("repeat", 0, 3.75), *((f"idle{i}", 0, 3.75) for i in range(10)),
             ("reset", 0, 4), ("press", 0, 3.75), ("rawLoss", 0, 3.75), ("rawFresh", 0, 3.5),
             ("gone", 0, 3.5), ("fresh", 0, 3.25), ("rapid", -.25, 3.25), ("held", -.5, 3.25),
             ("outside", 0, 4), ("wheelOut", 0, 4), ("wheelIn", 0, 2), ("wheelReset", 0, 4),
             ("pinchOut", 0, 4), ("pinchIn", 0, 2), ("pinchReset", 0, 4)]
    require(len(rows) == 2*len(steps), "missing Studio input replay")
    frame = 6
    for scale in (1, 2):
        previous = None
        count = 480*240*scale**2
        for name, x, z in steps:
            moved = (x, z) != previous
            frame += int(moved)
            match = re.fullmatch(rf"input scale={scale} step={name} frame={frame} x=(\S+) z=(\S+)"
                                 rf" pixels={count} changed=(0|[1-9]\d*)", rows.pop(0))
            require(match and abs(float(match[1])-x) < 1e-12 and abs(float(match[2])-z) < 1e-12,
                    f"wrong input camera at {scale}x {name}")
            changed = int(match[3])
            require(changed <= count and (changed > 0) == (moved and previous is not None),
                    f"wrong pixel change at {scale}x {name}")
            previous = (x, z)


def verify(tests, metal):
    check_trace(tests)
    check_interruptions_and_bounds(tests)
    check_frames(metal)
    require(passed(tests, "ordered_input") == [
        f"ordered dpi_scale={dpi} repeat_idle=10 fresh=raw,gone rapid=D zoom=wheel,pinch"
        for dpi in (1, 2)], "missing ordered input checks")
    summaries = re.findall(r"^test result: ok\. (\d+) passed; 0 failed; 0 ignored;", tests, re.M)
    counts = sorted(int(n) for n in summaries if n != "0")
    require(len(summaries) == tests.count("test result:") and counts == [1, 3]
            and "FAILED" not in tests, "wrong test outcomes")
    check_input(metal)


def main():
    (ROOT / "target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="navigation-", dir=ROOT / "target"))
    print(out, flush=True)
    run(out, "admission", sys.executable, "-B", "tools/check_admission.py",
        "--purpose", "internal", "--sample", "mock-11")
    tests = run(out, "matrices", "cargo", "test", "--workspace", "--locked", "--offline",
                "--target", TARGET, "--lib", "navigation_", "--", "--nocapture", "--test-threads=1")
    probe = executable(ROOT / "target/admission/cargo-test.jsonl", ROOT / "target")
    log = run(out, "metal", probe, mode="navigation").read_text()
    verify(tests.read_text(), log)
    for line in log.splitlines():
        if line.startswith(("compare size=", "navigation frame=", "input scale=")):
            print(line)
    print("PASS #115 matrices, interruptions, extreme distances and Studio Metal", out)


if __name__ == "__main__":
    main()
