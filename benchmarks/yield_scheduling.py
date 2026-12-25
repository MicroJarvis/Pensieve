"""Measure #105 locally or independently validate and summarize the captured Metal events."""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import tempfile

from zero_copy import ROOT, gate, require, run

S = 1_000_000_000
MS = 1_000_000
TEST = "training::probe::replay::million"
REPEATS = {"fixed": 2, "fifo": 1, "A": 3, "B": 3, "C": 3}
SOURCES = ["benchmarks/million.rs", "crates/pensieve-brush/src/training/synthetic.rs",
           "crates/pensieve-brush/src/compute/import.rs", "benchmarks/yield_scheduling.rs", "crates/pensieve-brush/src/training/probe.rs",
           "crates/pensieve-application/src/scheduling.rs", "crates/pensieve-brush/src/training.rs",
           "Cargo.lock"]


def capture(regression):
    (ROOT / "target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="yield-", dir=ROOT / "target"))
    print(out, flush=True)
    for name, args in (("head", ["git", "rev-parse", "HEAD"]), ("status", ["git", "status", "--short"]),
                       ("cpu", ["sysctl", "machdep.cpu.brand_string", "hw.memsize", "hw.ncpu"]),
                       ("power", ["pmset", "-g", "batt"]), ("system", ["system_profiler", "SPDisplaysDataType"]),
                       ("rust", ["rustc", "-vV"]), ("os", ["sw_vers"]), ("sources", ["shasum", "-a", "256", *SOURCES])):
        run(out, name, args)
    for training in (False, True):
        directory = out / ("training" if training else "default")
        directory.mkdir()
        probe = gate(directory, training, regression, training_sample="synthetic-105")
    if regression:
        run(out, "fmt", ["cargo", "fmt", "--all", "--", "--check"])
        run(out, "diff", ["git", "diff", "--check"])
    expected = (directory / "probe.sha256").read_text().split()[0]
    for name in ["fixed1", "fixed2", "fifo1"] + [
            f"{case}{i}" for i, order in enumerate(("ABC", "BCA", "CAB"), 1) for case in order]:
        with probe.open("rb") as src:
            require(hashlib.file_digest(src, "sha256").hexdigest() == expected, "training executable changed")
        run(out, name, [probe, "--ignored", "--exact", TEST, "--nocapture"], name[:-1])
    run(out, "controls", [sys.executable, "-B", "benchmarks/test_yield_scheduling.py", out])
    return out


def trajectory(case):
    if case == "C":
        return []
    ticks = range(-4000, 10000) if case == "A" else range(6000)
    return [(i + 4000) * 5 * MS for i in ticks if not 80 <= i % 200 < 100]


def loads(data):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate key")
        return dict(pairs)

    def reject(token):
        raise ValueError(f"invalid number {token}")

    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def read(out, case, repeat=1):
    lines = [line.strip() for line in (out / f"{case}{repeat}.log").read_text().splitlines() if line.strip()]
    require(lines[-2] == f"test {TEST} ... ok" and re.fullmatch(
        r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out; finished in \d+(?:\.\d+)?s",
        lines[-1]), "incomplete Metal test")
    bindings = [line.split("binding=")[1] for line in lines if "binding=" in line]
    require(len(bindings) == 5 and len(set(bindings)) == 1, "mixed or missing GPU binding")
    header, *rows, end = [loads(line) for line in lines if line.startswith("{")]
    info, = [line for line in lines if line.startswith("adapter_info=")]
    require(info.startswith(f'adapter_info=AdapterInfo {{ name: "{header["adapter"]}",')
            and f'driver_info: "{header["driver"]}", backend: {header["backend"]},' in info,
            "header does not match GPU adapter")
    verify(case, header, rows, end)
    return header, rows


def integers(row, fields):
    return all(type(row.get(k)) is int and row[k] >= 0 for k in fields.split())


def verify(case, header, rows, end):
    scripted = case in ("fixed", "fifo")
    expected = dict(case=case, seed=105, model="synthetic-105", target="synthetic-97", backend="Metal",
                    budget=4 << 30, active=236000000 if case == "A" else 756125000, lpips_loss_weight=0,
                    size=[1920, 1080], present=False, warm_ns=10*S, drag_ns=20*S, release_ns=50*S,
                    end_ns=70*S, scripted=scripted)
    require(all(header[k] == v and isinstance(header[k], bool) == isinstance(v, bool)
                for k, v in expected.items()) and header["adapter"], "unexpected run metadata")
    require(integers(header, "seed budget active warm_ns drag_ns release_ns end_ns")
            and all(type(n) is int for n in header["size"]), "invalid integer metadata")
    verify_operations(case, rows, end)


def verify_operations(case, rows, end, *, native=False):
    scripted = case in ("fixed", "fifo")
    inputs = trajectory(case)
    arrivals = []
    latest = step = frame = telemetry = 0
    done = -1
    losses = []
    for i, row in enumerate(rows):
        where = f"{case} operation {i + 1}"
        require(integers(row, "points degree visible camera skipped frame step latest pending"), f"{where}: integer")
        begin = row["begin"]
        require(type(begin) is int and type(row["done"]) is int and done < begin < row["done"]
                and (scripted or begin < 70*S), f"{where}: time")
        done = row["done"]
        require(row["points"] == 1_000_000 and row["degree"] == 3 and 0 < row["visible"] <= row["points"],
                f"{where}: model")
        if scripted and 3 <= i < 19:
            arrivals.extend([begin] * 4)
        due = len(arrivals) if scripted else bisect_right(inputs, begin)
        require(row["latest"] == due, f"{where}: missing input")
        fifo = case == "fifo"
        camera = frame + 1 if fifo and frame < due else (due if due > latest else 0)
        require(row["camera"] == camera, f"{where}: wrong camera or failed yield")
        require(row["skipped"] == (0 if fifo else max(0, due - latest - 1)), f"{where}: skips")
        latest = due
        if camera:
            frame += 1
            t = inputs[camera - 1]
            yaw = 0.55 * math.sin((t - 20*S) / (6*S) * math.tau)
            require(integers(row, "input") and type(row["yaw"]) in (int, float)
                    and row["input"] == (arrivals[camera - 1] if scripted else t)
                    and abs(row["yaw"] - yaw) < 1e-5 and row["loss"] is None, f"{where}: pose")
        else:
            step += 1
            require(case != "A" and row["input"] is None and row["yaw"] is None
                    and type(row["loss"]) in (int, float) and math.isfinite(row["loss"]), f"{where}: training")
            losses.append(row["loss"])
        require((row["step"], row["frame"], row["pending"]) == (step, frame, due - frame if fifo else 0),
                f"{where}: counters or backlog")
        tick = case != "A" and done >= telemetry
        require(row["telemetry"] is tick, f"{where}: telemetry")
        if tick:
            telemetry = done + 125*MS
    elapsed = end["elapsed"]
    # Native runs must also wait for the last UI submission and next repaint.
    # The offline test has only the final log write or a single idle tick left.
    require(integers(end, "frames inputs steps elapsed") and end == dict(frames=frame, inputs=latest, steps=step, elapsed=elapsed)
            and type(elapsed) is int and 0 < elapsed - done <= (500 if native else 10)*MS, "bad totals or missing tail")
    if case != "A":
        require(len(set(losses)) > 1, "no change in loss")
    if scripted:
        require((step, frame, latest) == (10, 64 if fifo else 16, 64), "incomplete fixed replay")
    else:
        require(elapsed >= 70*S, "incomplete time window")
        if case == "B":
            require(latest == len(inputs) and any(r["skipped"] for r in rows), "missing drag")
            for a, b in [(10, 20), (20, 50), (50, 70)]:
                segment = {r["loss"] for r in rows if not r["camera"] and a*S <= r["begin"] < r["done"] < b*S}
                require(len(segment) >= 2, f"no training progress in {a}..{b}")


def percentiles(values):
    values = sorted(values)
    return [values[math.ceil(p * len(values)) - 1] / MS for p in (0.50, 0.95)]


def report(rows):
    windows = [(10, 20), (20, 50), (50, 70)]
    steps = [r["done"] for r in rows if not r["camera"]]
    drag = [r for r in rows if r["camera"] and 20*S <= r["input"] <= r["done"] < 50*S]
    result = dict(steps_s=[sum(a*S <= t < b*S for t in steps) / (b-a) for a, b in windows],
                  telemetry_hz=sum(r["telemetry"] for r in rows if 10*S <= r["done"] < 70*S) / 60)
    if drag:
        # A is continuously moving. Attribute skips to the input window even when
        # the replacing frame is selected across its trailing edge.
        selected = sum(bool(r["camera"]) and 20*S <= r["input"] < 50*S for r in rows)
        latency = [r["done"] - r["input"] for r in drag]
        result.update(completed=len(drag), completion_fps=len(drag)/30,
                      frame_ms=percentiles([b["done"] - a["done"] for a, b in zip(drag, drag[1:])]),
                      service_ms=percentiles([r["done"] - r["begin"] for r in drag]),
                      latency_ms=percentiles(latency), first_ms=(drag[0]["done"] - 20*S)/MS,
                      max_latency_ms=max(latency)/MS,
                      skipped=len(trajectory("B")) - selected, late=selected-len(drag),
                      pending=max(r["pending"] for r in rows))
    return result


def recovery(active, control):
    # Two complete consecutive one-second windows, within 10% of paired C's median.
    def bins(rows, start):
        counts = [0] * (70-start)
        for r in rows:
            if not r["camera"] and start*S <= r["done"] < 70*S:
                counts[r["done"] // S - start] += 1
        return counts

    c = bins(control, 10)
    base = median(c)
    require(base > 0, "missing control")
    b = bins(active, 50)
    stable = [0.9*base <= rate <= 1.1*base for rate in b]
    confirm = next((i+2 for i in range(len(b)-1) if stable[i] and stable[i+1]), None)
    first = next(r for r in active if not r["camera"] and r["begin"] >= 50*S)
    return dict(c_bins=c, b_bins=b, c_median=base, confirmation_s=confirm,
                first_train_ms=(first["done"] - 50*S)/MS, resumed_steps=sum(b),
                first_step=first["step"], last_step=max(r["step"] for r in active if r["done"] < 70*S))


def compare(first, second):
    fields = ("points", "degree", "frame", "step", "camera", "yaw", "latest", "pending", "skipped")
    for i, (a, b) in enumerate(zip(first, second, strict=True), 1):
        for field in fields:
            require(a[field] == b[field], f"fixed replay {i}: different {field}")


def validate_capture(out):
    source = "".join(f"{hashlib.sha256(Path(path).read_bytes()).hexdigest()}  {path}\n" for path in SOURCES)
    require(source == (out / "sources.log").read_text(), "workload sources do not match this checkout")
    runs = {}
    adapters = set()
    for name, label in (("cpu", "machdep.cpu.brand_string"), ("system", "Chipset Model")):
        path = out / f"{name}.log"
        if path.exists():
            model, = [line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                      if line.strip().startswith(label + ":")]
            adapters.add(model)
    for case, count in REPEATS.items():
        seen = {}
        for i in range(1, count + 1):
            header, rows = read(out, case, i)
            adapters.add(header["adapter"])
            require(len(adapters) == 1, "inconsistent capture hardware")
            # Compare all operation boundaries independently of JSON formatting and process metadata.
            timing = tuple((row["begin"], row["done"]) for row in rows)
            if timing in seen:
                raise ValueError(f"duplicate timing: {case}{seen[timing]} and {case}{i}")
            seen[timing] = i
            runs[case, i] = rows
    compare(runs["fixed", 1], runs["fixed", 2])
    return runs


def summarize(out):
    runs = validate_capture(out)
    first = runs["fixed", 1]
    fifo = runs["fifo", 1]
    stale = sum(0 < r["camera"] < r["latest"] for r in fifo)
    require(stale > 0, "FIFO failed to expose stale camera")
    results = dict(fixed=dict(identical=True, frames=first[-1]["frame"], steps=first[-1]["step"],
                              skipped=sum(r["skipped"] for r in first),
                              latency_ms=percentiles([r["done"] - r["input"] for r in first if r["camera"]])),
                   fifo=dict(stale=stale, pending=max(r["pending"] for r in fifo),
                             latency_ms=percentiles([r["done"] - r["input"] for r in fifo if r["camera"]])))
    for i in range(1, 4):
        a, b, c = (runs[case, i] for case in "ABC")
        results[i] = dict(A=report(a), B=report(b), C=report(c), recovery=recovery(b, c))
        require(all("completion_fps" in results[i][case] for case in "AB"), "missing drag frames")
    results["median"] = {}
    for case in "ABC":
        summary = {}
        for key in results[1][case]:
            values = [results[i][case][key] for i in range(1, 4)]
            summary[key] = list(map(median, zip(*values))) if isinstance(values[0], list) else median(values)
        results["median"][case] = summary
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--purpose", choices=["internal-training"])
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    if args.verify and args.regression:
        parser.error("--regression needs --purpose internal-training")
    os.chdir(ROOT)
    folder = args.verify or capture(args.regression)
    data = json.dumps(summarize(folder), indent=2, allow_nan=False)
    print(data)
    if not args.verify:
        (folder / "results.json").write_text(data + "\n")
        print(folder)
