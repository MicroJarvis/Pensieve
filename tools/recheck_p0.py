"""Replay #106 archives, compare saved reports, cross-check raw counts and run corruption controls."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SECOND = 1_000_000_000


def run(script, *args):
    return subprocess.check_output([sys.executable, "-B", ROOT / "benchmarks" / script, *args])


def recompute(folder, *flags):
    data = run("verdict.py", "--verify", folder, *flags)
    if data != (folder / "results.json").read_bytes():
        raise ValueError(f"saved report differs from replay in {folder}")
    return json.loads(data)


def cross_check(folder, expected):
    # Rebuild operation identity from cumulative counters rather than row position.
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_bytes().splitlines()]
    start, = [r["start"] for r in rows if "start" in r]
    memory = [r for r in rows if "metal" in r]
    ops = {r["frame"] + r["step"]: r for r in rows if "begin" in r}
    config, *frames, end = map(json.loads, (folder / "screen.jsonl").read_bytes().splitlines())
    first = {}
    for record in frames:
        if record["status"] != 0 or record["op"] in (0, 0xffffff):
            continue
        op = ops[record["op"]]
        timestamp = record["ticks"] * config["numer"] // config["denom"] - start
        if timestamp < op["done"]:
            raise ValueError(f"premature display in {folder}")
        if op["frame"]:
            first.setdefault(op["frame"], timestamp)
    count = sum(20*SECOND <= t < 50*SECOND for t in first.values())
    measured = [op for op in ops.values() if 10*SECOND <= op["done"] < 70*SECOND]
    steps = sum(op["loss"] is not None for op in measured)
    ticks = sum(op["telemetry"] for op in measured)
    peak = max(r["metal"] for r in memory)
    sample_peak = max(r["metal"] for r in memory if 10*SECOND <= r["host"]-start < 70*SECOND)
    if not (expected.get("presented", 0) == count and expected.get("fps", 0) == count/30
            and expected["steps_sample_s"] == steps/60 and expected["telemetry_hz"] == ticks/60
            and expected["peak"] == peak and expected["delta"] == peak-rows[0]["baseline"]):
        raise ValueError(f"independent counts disagree in {folder}")
    return dict(displayed=count, steps=steps, telemetry=ticks, sample_peak_bytes=sample_peak,
                samples=len(memory), video_frames=end["frames"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("pressure", type=Path)
    args = parser.parse_args()
    pressure = recompute(args.pressure, "--pressure", "--windows", args.windows)
    summary = recompute(args.windows)
    counts = {}
    for case in "ABC":
        values = []
        for i in "123":
            name = case + i
            counts[name] = cross_check(args.windows / name, summary[i][case])
            values.append(counts[name]["displayed"])
        if median(values)/30 != summary["median"][case].get("fps", 0):
            raise ValueError(f"{case} median differs")
    run("test_verdict.py", args.windows, "--pressure", args.pressure)
    run("test_verdict_units.py", "--pressure", args.pressure, "--windows", args.windows)
    print(json.dumps(dict(counts=counts, windows=summary, pressure=pressure), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
