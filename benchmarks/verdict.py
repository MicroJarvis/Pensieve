"""#106. Capture locally with explicit admission, or verify archived events and every movie frame."""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
from statistics import median
import subprocess
import sys
import tempfile

from yield_scheduling import (S, MS, SOURCES, integers, loads, verify_operations, recovery, percentiles, trajectory)
from zero_copy import ROOT, TARGET, gate, require, run

ORDER = [f"{case}{i}" for i, order in enumerate(("ABC", "BCA", "CAB"), 1) for case in order]
FILES = ("raw.jsonl", "device.log", "screen.jsonl", "window.mp4", "power.log")
WORKLOAD = SOURCES + ["benchmarks/verdict.rs", "benchmarks/packed.wgsl", "benchmarks/window.swift",
                      "apps/studio/src/existing.rs", "apps/studio/tests/verdict/window.rs",
                      "crates/pensieve-brush/Cargo.toml", "crates/pensieve-ui/src/lib.rs"]
END = 0xffffff
PLATFORM = ("cpu.log", "system.log", "os.log", "rust.log", "swift.log", "ffmpeg.log",
            "training/isolation.log", "default/isolation.log", "training/verdict.sha256")


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"missing source file {path}")
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def sources():
    return {path: sha(ROOT / path) for path in WORKLOAD}


def read(path):
    with path.open() as src:
        for line in src:
            require(line.endswith("\n"), f"truncated {path}")
            row = loads(line)
            require(type(row) is dict, f"invalid row {path}")
            yield row


def keys(row, fields):
    require(set(row) == set(fields.split()), f"expected fields {fields}")


def numbers(row, fields):
    require(integers(row, fields), f"expected integers {fields}")


def fixed(actual, expected):
    require(type(actual) is type(expected) and actual == expected, f"expected {expected}")
    if isinstance(actual, list):
        for a, b in zip(actual, expected, strict=True):
            fixed(a, b)


def binding_identity(lines, head):
    # The pointer and wgpu handle hashes are local to this process. Validate
    # registration -> import -> service -> optional eframe attachment in order.
    require(0 < head["registry"] < 2**64 and type(head["driver"]) is str, "invalid Metal registry or driver")
    log = [s for s in lines if "binding=" in s or not s.startswith(("{", "viewport ", "surface="))]
    window = head["run"] != "D"
    require(len(log) == (6 if window else 5)
            and log[0] == f'run={head["run"]} nonce={head["nonce"]} pid={head["pid"]}', "device log identity or binding")
    _, registered, info, imported, service, *ui = log
    binding = re.fullmatch(r"init registered GPU binding=0x([0-9a-f]{1,16}) instance=([0-9a-f]{1,16}) "
                           r"adapter=([0-9a-f]{1,16}) device=([0-9a-f]{1,16}) queue=([0-9a-f]{1,16})", registered)
    require(binding and all(int(value, 16) for value in binding.groups()), "invalid GPU registration")
    suffix = registered.removeprefix("init registered GPU")
    require(imported == "import Burn/CubeCL" + suffix
            and (not window or ui == ["eframe RenderState Existing" + suffix]), "GPU binding mismatch")
    require(info.startswith(f'adapter_info=AdapterInfo {{ name: "{head["adapter"]}",')
            and f'driver_info: "{head["driver"]}", backend: {head["backend"]},' in info, "adapter mismatch")
    # This single-device probe imports exactly one Existing device per process.
    match = re.fullmatch(r"device=Wgpu\(WgpuDevice \{ kind: Existing\(0\), backend: Auto \}\) "
                         r"service=ServiceId \{ device: DeviceId \{ type_id: 5, index_id: 0 \}, "
                         r"service: TypeId\(0x([0-9a-f]{32})\) \}", service)
    require(match and int(match[1], 16), "invalid Existing service")
    return head["registry"], info, match[1]


def process(folder, name):
    head, *events, tail = read(folder / "raw.jsonl")
    keys(head, "run nonce pid adapter backend driver registry baseline host seed model target size lpips_loss_weight budget times")
    numbers(head, "nonce pid registry baseline host seed budget")
    require(head["run"] == name and 0 < head["nonce"] < 2**32 and head["pid"] > 0
            and head["registry"] > 0 and type(head["driver"]) is str, f"{name} identity")
    fixed(head["size"], [1920, 1080])
    fixed(head["times"], [10*S, 20*S, 50*S, 70*S])
    require(type(head["lpips_loss_weight"]) is float and head["lpips_loss_weight"] == 0., "loss weight")
    require(head["adapter"] == "Apple M5 Max" and head["baseline"] > 0, "unexpected device")
    keys(tail, "samples released exit")
    numbers(tail, "samples released exit")
    require(tail["released"] == 0, "unreleased budget")
    memory, rows, paints, completed, starts, ends = [], [], [], [], [], []
    for event in events:
        if "sample" in event:
            keys(event, "sample host metal")
            numbers(event, "sample host metal")
            require(event["sample"] == len(memory) and event["metal"] > 0, "memory gap")
            memory.append(event)
        elif "begin" in event:
            keys(event, "begin done frame step camera input yaw latest skipped pending points degree visible "
                        "loss telemetry hits offscreen pool")
            numbers(event, "hits")
            pool = event["pool"]
            require(type(pool) is list and len(pool) == 2 and all(type(x) is int for x in pool)
                    and 0 < pool[0] <= pool[1], "invalid pool usage")
            if event["camera"]:
                numbers(event, "offscreen begin done")
                require(event["begin"] < event["offscreen"] < event["done"] and event["hits"] > 0,
                        "invalid render stages")
            else:
                require(event["offscreen"] is None and event["hits"] == 0, "unexpected render")
            rows.append(event)
        elif "start" in event:
            keys(event, "start active size scale sync latency")
            numbers(event, "start active latency")
            starts.append(event)
        elif "elapsed" in event:
            ends.append(event)
        else:
            key, dest = ("paint", paints) if "paint" in event else ("complete", completed)
            keys(event, key + " host")
            numbers(event, key + " host")
            dest.append((event[key], event["host"]))
    start, = starts
    end, = ends
    base = start["start"]
    fixed(start["size"], [960.0, 540.0])
    require(type(start["scale"]) is float and start["scale"] in (1., 2.)
            and start["sync"] == "Fifo" and start["latency"] == 1, "surface changed")
    case = name[0]
    require(head["seed"] == 105 and head["model"] == "synthetic-105" and head["target"] == "synthetic-97"
            and head["backend"] == "Metal" and head["budget"] == 4 << 30
            and start["active"] == (236000000 if case == "A" else 756125000) + 1920*1080*4, "workload changed")
    verify_operations(case, rows, end, native=True)
    require(rows[0]["begin"] == 0 and base + end["elapsed"] < tail["exit"], "bad run bounds")
    require(tail["samples"] == len(memory) and head["host"] < memory[0]["host"] < base
            and base + 70*S <= memory[-1]["host"] < tail["exit"], "short memory trace")
    stamps = [head["host"], *(m["host"] for m in memory), tail["exit"]]
    require(all(0 < b-a <= 250*MS for a, b in zip(stamps, stamps[1:])), "memory sample gap")
    require(len(paints) == len(completed) and paints[-1][0] == END, "missing UI completion")
    painted = {}
    prev = prev_op = 0
    for (op, t), (done_op, finish) in zip(paints, completed, strict=True):
        require(op == done_op and prev_op <= op and prev < t < finish < tail["exit"], "UI pairing")
        if 0 < op < END:
            require(op <= len(rows) and rows[op-1]["done"] <= t-base, "unready attachment")
        painted.setdefault(op, t)
        prev, prev_op = finish, op
    require(painted.get(END, 0) >= base + end["elapsed"], "premature end marker")
    require(set(painted) == {0, END, *range(1, len(rows)+1)}, "missing UI paint")
    device = (folder / "device.log").read_text()
    binding_identity(device.splitlines(), head)
    require('viewport registered image=User(' in device and 'size: (1920, 1080, 1)' in device, "viewport attachment")
    require(all(int(t) < base for t in re.findall(r"surface=.* at (\d+)", device)), "occluded surface")
    return head, start, rows, memory, painted


# Synthetic-105 projects a bright sheet on a dark background. Area averaging
# into 12x10 cells also preserves each of the 64 marker bits in row zero.
LIT = bytes(int(y >= 40) for y in range(256))
DARK = bytes(int(y <= 15) for y in range(256))


def viewport(image, index):
    # Exclude the entire HUD. Check the sheet's area, width and vertical
    # contrast independently of any change in the per-operation overlay.
    body = image[7*80:52*80]
    lit = body.translate(LIT)
    upper, lower = (sum(sum(image[y*80+30:y*80+50]) for y in range(top, top+8))
                    for top in (10, 37))
    require(1450 <= lit.count(1) <= 2200 and body.translate(DARK).count(1) >= 1250
            and lower - upper > 15*160, f"invalid viewport content {index}")
    total = 0
    for y in range(3, 35):
        row = lit[y*80:(y+1)*80]
        left, right = row.find(1), row.rfind(1)
        require(32 <= right-left <= 49 and row.count(1) >= 32, f"invalid viewport shape {index}")
        total += left + right
    return total / 64


def movie(path, nonce, frames, rows, case):
    # Independent of container-reported FPS, frame count and the recorder's decoder.
    probe = loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height:packet=pts_time", "-of", "json", path]))
    stream, = probe["streams"]
    require(stream == dict(codec_name="h264", width=960, height=540), "unexpected movie")
    packets = probe["packets"]
    require(len(packets) == len(frames), "movie packet count")
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-vf",
            "scale=80:54:flags=area,format=gray", "-fps_mode", "passthrough",
            "-enc_time_base", "demux", "-f", "rawvideo", "-"])
    size = 80*54
    require(len(data) == len(frames)*size, "incomplete decoded video")
    # A training operation keeps the previous camera attachment. The initial
    # model and the stationary C control use the unrotated camera throughout.
    poses = [(0., None)]
    for row in rows:
        poses.append((row["yaw"], row["input"]) if row["camera"] else poses[-1])
    sweeps = [([], []) for _ in range(5)]
    for i, frame in enumerate(frames):
        pts = float(packets[i]["pts_time"])
        require(abs(pts - (frame["host"]-frames[0]["host"])/S) < 0.00005, f"movie timestamp {i}")
        image = data[i*size:(i+1)*size]
        pixels = image[8:72]
        require(all(p < 65 or p > 190 for p in pixels), f"unreadable marker {i}")
        code = sum((p > 128) << (63-j) for j, p in enumerate(pixels))
        require(code == (0xa5 << 56 | nonce << 24 | frame["op"]), f"movie identity {i}")
        center = viewport(image, i)
        op = frame["op"]
        yaw, t = poses[-1 if op == END else op]
        # Empirical projection envelope for this fixture, in grid cells.
        require(abs(center - (39.5 - 7.5*yaw)) <= 1.25, f"viewport pose mismatch {i}")
        if 0 < op < END and rows[op-1]["camera"] and 20*S <= t < 50*S and abs(yaw) >= 0.45:
            sweeps[(t-20*S)//(6*S)][int(yaw < 0)].append(center)
    if case in ("A", "B"):
        for cycle, (left, right) in enumerate(sweeps):
            require(left and right and median(right)-median(left) > 6,
                    f"missing viewport motion in drag cycle {cycle}")


def screen(folder, head, start, rows, painted):
    config, *frames, end = read(folder / "screen.jsonl")
    keys(config, "pid nonce run window display refresh maximum numer denom")
    numbers(config, "pid nonce window display maximum numer denom")
    require(all(config[key] == head[key] for key in ("pid", "nonce", "run"))
            and type(config["refresh"]) in (int, float) and 0 <= config["refresh"] <= config["maximum"]
            and all(config[k] > 0 for k in ("display", "window", "maximum", "numer", "denom")), "screen identity")
    numbers(end, "frames end")
    require(end == dict(frames=len(frames), end=frames[-1]["host"]), "screen totals")
    base = start["start"]
    require(frames[0]["op"] == 0 and frames[0]["host"] < base and frames[-1]["op"] == END
            and base+70*S <= frames[-1]["host"] < base+71*S, "screen coverage")
    prev, op = 0, 0
    shown = {}
    for i, f in enumerate(frames):
        keys(f, "index op ticks host status")
        numbers(f, "index op ticks host status")
        t = f["host"]
        require(f["index"] == i and (f["status"] == 0 or (i == 0 and f["status"] == 4))
                and t == f["ticks"]*config["numer"]//config["denom"] and t > prev
                and op <= f["op"] and f["op"] in painted and t >= painted[f["op"]], "invalid presentation")
        op, prev = f["op"], t
        if 0 < op < END:
            # The same resident image can be redrawn with an updated training HUD.
            frame = rows[op-1]["frame"]
            if frame:
                shown.setdefault(frame, t-base)
    require(max(b["host"]-max(a["host"], base+10*S) for a, b in zip(frames, frames[1:])
                if b["host"] >= base+10*S) < S, "missing screen interval")
    return config, frames, shown


def stage(t):
    if t < 0:
        return "setup"
    for boundary, label in [(10, "warm"), (20, "pre"), (50, "comparison"), (70, "post")]:
        if t < boundary*S:
            return label
    return "drain"


def metrics(head, start, rows, memory, shown):
    case = head["run"][0]
    peak = max(memory, key=lambda r: r["metal"])
    offset = peak["host"] - start["start"]
    steps = [r["done"] for r in rows if not r["camera"]]
    result = dict(
        memory_hz=(len(memory)-1)*S/(memory[-1]["host"]-memory[0]["host"]),
        baseline=head["baseline"], peak=peak["metal"], delta=peak["metal"]-head["baseline"],
        peak_ns=offset, peak_stage=stage(offset), active=start["active"],
        pool_in_use=max(r["pool"][0] for r in rows), pool_reserved=max(r["pool"][1] for r in rows),
        budget_margin=head["budget"]-peak["metal"],
        steps_s=[sum(a*S <= t < b*S for t in steps)/(b-a) for a, b in [(10, 20), (20, 50), (50, 70)]],
        steps_sample_s=sum(10*S <= t < 70*S for t in steps)/60,
        telemetry_hz=sum(r["telemetry"] for r in rows if 10*S <= r["done"] < 70*S)/60,
        pending=max(r["pending"] for r in rows))
    if case == "C":
        return result
    renders = {r["frame"]: r for r in rows if r["camera"]}
    # Frame-number distance at each attachment completion. A later display
    # supersedes earlier missed frames. This includes capture omissions.
    presentations = [0, *shown]
    times_shown = list(shown.values())
    gaps = [n - presentations[bisect_right(times_shown, r["done"])]
            for n, r in renders.items() if 20*S <= r["done"] < 50*S]
    drag = {n for n, r in renders.items() if 20*S <= r["input"] < 50*S}
    visible = [(n, t) for n, t in shown.items() if 20*S <= t < 50*S]
    aligned = [(n, t) for n, t in visible if n in drag]
    require(len(aligned) > 1, "missing distinct drag presentations")
    target = 60 if case == "A" else 30
    times = [t for _, t in visible]
    result.update(
        presented=len(times), fps=len(times)/30, target=target, gap=target-len(times)/30,
        max_display_lag_frames=max(gaps), unseen=len(drag-shown.keys()),
        aligned_fps=len(aligned)/30,
        sample_fps=sum(10*S <= t < 70*S for t in shown.values())/60,
        frame_ms=percentiles([b-a for a, b in zip(times, times[1:])]),
        latency_ms=percentiles([t-renders[n]["input"] for n, t in aligned]),
        first_ms=(aligned[0][1]-20*S)/MS,
        render_ms=percentiles([renders[n]["done"]-renders[n]["begin"] for n in drag]),
        brush_ms=percentiles([renders[n]["offscreen"]-renders[n]["begin"] for n in drag]),
        display_ms=percentiles([t-renders[n]["done"] for n, t in aligned]),
        skipped=len(trajectory("B"))-len(drag),
        late=sum(shown[n] >= 50*S for n in drag & shown.keys()),
        carry=len(times)-len(aligned), max_hits=max(renders[n]["hits"] for n in drag))
    return result


def digest(folder):
    return {file: sha(folder / file) for file in FILES}


def check_host(out):
    training = out / "training"
    binary, path = (training / "verdict.sha256").read_text().strip().split("  ", 1)
    require(re.fullmatch("[a-f0-9]{64}", binary) and Path(path).name.startswith("verdict-")
            and any(s.startswith(f"OK: local only {path} full BPK at ") and s.endswith(f"sha256={binary}")
                    for s in (training / "isolation.log").read_text().splitlines()), "probe admission")
    require("OK: default weight-free build" in (out / "default/isolation.log").read_text(), "isolation missing")
    require("Apple M5 Max" in (out / "cpu.log").read_text()
            and "Apple M5 Max" in (out / "system.log").read_text(), "capture host")
    return binary


def validate(out):
    manifest = loads((out / "manifest.json").read_bytes())
    require(manifest["platform"] == {key: sha(out / key) for key in PLATFORM}, "changed host logs")
    require(manifest["sources"] == sources() and set(manifest["runs"]) == set(ORDER), "source mismatch")
    require(check_host(out) == manifest["binary"], "binary mismatch")
    previous = 0
    runs, identities, displays, recordings = {}, set(), set(), []
    for name in ORDER:
        folder = out / name
        record = manifest["runs"][name]
        require(record["files"] == digest(folder), f"{name} file digest")
        require("AC Power" in (folder / "power.log").read_text(), f"{name} unplugged")
        head, start, rows, memory, painted = process(folder, name)
        config, frames, shown = screen(folder, head, start, rows, painted)
        numbers(record, "pid nonce")
        require(all(record[k] == head[k] for k in ("pid", "nonce"))
                and head["host"] > previous, f"{name} reused process")
        previous = memory[-1]["host"]
        displays.add((head["registry"], head["driver"], start["scale"], config["display"],
                      config["refresh"], config["maximum"], config["numer"], config["denom"]))
        require(len(displays) == 1, "inconsistent run hardware")
        # Independent signatures survive reformatting, header rewrites and clock translations.
        for label, value in [
            ("nonce", head["nonce"]), ("pid", head["pid"]), ("window", config["window"]),
            ("movie", record["files"]["window.mp4"]),
            ("operations", tuple((r["begin"], r["done"]) for r in rows)),
            ("memory", tuple(m["host"]-memory[0]["host"] for m in memory)),
            ("display", tuple(f["ticks"]-frames[0]["ticks"] for f in frames)),
        ]:
            require((label, value) not in identities, f"{name} reused {label}")
            identities.add((label, value))
        recordings.append((folder / "window.mp4", head["nonce"], frames, rows, name[0]))
        runs[name] = rows, metrics(head, start, rows, memory, shown)
    for args in recordings:
        movie(*args)
    return runs


def summarize(out):
    runs = validate(out)
    result = {}
    for i in range(1, 4):
        group = {case: runs[f"{case}{i}"][1] for case in "ABC"}
        group["recovery"] = recovery(runs[f"B{i}"][0], runs[f"C{i}"][0])
        result[i] = group
    medians = {}
    for case, fields in result[1].items():
        medians[case] = summary = {}
        for key in fields:
            if key in ("peak_stage", "peak_ns", "c_bins", "b_bins"):
                continue
            values = [result[i][case][key] for i in range(1, 4)]
            if key == "confirmation_s":
                # Missing confirmation is right-censored at 20 s.
                mid = median(21 if v is None else v for v in values)
                summary[key] = mid if mid <= 20 else None
            elif isinstance(values[0], list):
                summary[key] = list(map(median, zip(*values, strict=True)))
            else:
                summary[key] = median(values)
    result["median"] = medians
    return result


def measure(out, probe, name):
    folder = out / name
    folder.mkdir()
    run(folder, "power", ["pmset", "-g", "batt"])
    require("AC Power" in (folder / "power.log").read_text(), "connect power before capture")
    nonce = secrets.randbelow(2**32 - 1) + 1
    env = os.environ | dict(PENSIEVE_RUN=name, PENSIEVE_NONCE=str(nonce))
    with (folder / "raw.jsonl").open("xb") as raw, (folder / "device.log").open("xb") as dev, \
            (folder / "screen.jsonl").open("xb") as video, (folder / "window.log").open("xb") as log:
        app = subprocess.Popen([probe], cwd=folder, env=env, stdout=raw, stderr=dev)
        try:
            args = [out / "window", str(app.pid), name, str(nonce)]
            (folder / "launch.txt").write_text(
                f"PENSIEVE_RUN={name} PENSIEVE_NONCE={nonce} {shlex.quote(str(probe))}\n"
                + shlex.join(map(str, args)) + "\n")
            subprocess.run(args, cwd=folder, stdout=video, stderr=log, check=True, timeout=115)
            require(app.wait(timeout=8) == 0, f"{name} application failure")
        finally:
            if app.poll() is None:
                app.kill()
                app.wait()
    head, start, rows, memory, painted = process(folder, name)
    _, frames, shown = screen(folder, head, start, rows, painted)
    movie(folder / "window.mp4", nonce, frames, rows, name[0])
    metrics(head, start, rows, memory, shown)
    return dict(nonce=nonce, pid=app.pid, files=digest(folder))


def match_windows(out, windows, identity, binary):
    require(binary == check_host(windows), "different verdict binaries")
    for name in ("cpu.log", "os.log"):
        require(sha(out / name) == sha(windows / name), "different capture hosts")
    for name in ORDER:
        folder = windows / name
        head = next(read(folder / "raw.jsonl"))
        device = (folder / "device.log").read_text().splitlines()
        require(identity == binding_identity(device, head), f"{name} pressure device mismatch")


def pressure(out, windows=None):
    manifest = loads((out / "pressure-manifest.json").read_bytes())
    require(manifest["sources"] == sources() and manifest["files"] ==
            {file: sha(out / file) for file in ("D.log", *PLATFORM)}, "pressure sources")
    binary = check_host(out)
    raw = (out / "D.log").read_text()
    require(raw.endswith("\n"), "truncated pressure log")
    lines = raw.splitlines()
    head, *events, tail = [loads(line) for line in lines if line.startswith("{")]
    keys(head, "run nonce pid adapter backend driver registry baseline host seed model target size lpips_loss_weight budget times")
    keys(tail, "exit samples released")
    numbers(head, "pid nonce host baseline seed budget registry")
    numbers(tail, "exit samples released")
    fixed(head["size"], [1920, 1080])
    fixed(head["lpips_loss_weight"], 0.0)
    require(head["run"] == "D" and head["times"] is None and head["adapter"] == "Apple M5 Max"
            and head["model"] == "synthetic-105" and head["target"] == "synthetic-97"
            and head["seed"] == 105 and head["backend"] == "Metal" and head["budget"] == 4 << 30
            and head["pid"] > 0 and 0 < head["nonce"] < 2**32, "pressure workload")
    identity = binding_identity(lines, head)
    require(lines[0].startswith("run=") and lines[1].startswith("init registered GPU ")
            and lines[2].startswith("adapter_info=") and lines[3].startswith("{") and lines[-1].startswith("{")
            and next(i for i, s in enumerate(lines) if s.startswith("device="))
            < next(i for i, s in enumerate(lines) if '"begin"' in s), "pressure registration order")
    if windows is not None:
        match_windows(out, windows, identity, binary)
    samples = [r for r in events if "sample" in r]
    *rows, refine = [r for r in events if "sample" not in r]
    require(len(rows) == 200 and tail["released"] == 0 and len(samples) == tail["samples"], "pressure totals")
    last = head["host"]
    for i, sample in enumerate(samples):
        keys(sample, "sample host metal")
        numbers(sample, "sample host metal")
        require(sample["sample"] == i and 0 < sample["host"]-last < 250*MS and sample["metal"] > 0,
                "pressure memory gap")
        last = sample["host"]
    require(0 < tail["exit"]-last < 250*MS, "pressure tail")
    telemetry = 0
    for i, row in enumerate(rows, 1):
        keys(row, "begin done frame step camera input yaw latest skipped pending points degree visible "
                  "loss telemetry hits offscreen pool")
        numbers(row, "begin done step points degree frame visible camera hits latest skipped pending")
        require(all(row[key] == 0 for key in ("camera", "hits", "latest", "skipped", "pending"))
                and all(row[key] is None for key in ("input", "yaw", "offscreen"))
                and row["telemetry"] is (row["done"] >= telemetry), "pressure events")
        if row["telemetry"]:
            telemetry = row["done"] + 125*MS
        pool = row["pool"]
        require(type(pool) is list and len(pool) == 2 and all(type(n) is int for n in pool)
                and 0 < pool[0] <= pool[1], "pressure pool")
        require((row["step"], row["points"], row["degree"], row["frame"]) == (i, 1_000_000, 3, 0)
                and 0 < row["visible"] <= row["points"] and row["begin"] < row["done"]
                and (i == 1 or rows[i-2]["done"] < row["begin"])
                and type(row["loss"]) is float and math.isfinite(row["loss"]) and row["loss"] > 0, "pressure training")
    losses = [row["loss"] for row in rows]
    require(all(len(set(losses[i:i+50])) > 1 for i in range(0, 200, 50))
            and median(losses[-50:]) < median(losses[:50]), "no pressure training progress")
    keys(refine, "start refine refined rendered resumed active points added pruned visible hits loss")
    numbers(refine, "start refine refined rendered resumed active points added pruned visible hits")
    require(head["host"] < refine["start"] < refine["start"]+rows[-1]["done"] < refine["refine"]
            < refine["refined"] < refine["rendered"] < refine["resumed"] < tail["exit"]
            and refine["points"] == 1_000_000 + refine["added"] - refine["pruned"]
            and refine["added"] > refine["pruned"]
            and 0 < refine["visible"] <= refine["points"] <= 1_250_000 and refine["hits"] > 0
            and type(refine["loss"]) is float and math.isfinite(refine["loss"]) and refine["loss"] > 0,
            "pressure refine")
    peak = max(samples, key=lambda m: m["metal"])
    during = [m["metal"] for m in samples if refine["refine"] <= m["host"] < refine["refined"]]
    require(during and head["baseline"] > 0 and refine["active"] == 1709575650, "missing pressure evidence")
    return dict(baseline=head["baseline"], peak=peak["metal"], peak_host=peak["host"],
                delta=peak["metal"]-head["baseline"], refine_peak=max(during, default=None),
                memory_hz=(len(samples)-1)*S/(last-samples[0]["host"]), refine=refine)


def capture(regression, pressure_only):
    os.chdir(ROOT)
    (ROOT / "target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="verdict-", dir=ROOT / "target"))
    print(out, flush=True)
    for name, args in (
            ("head", ["git", "rev-parse", "HEAD"]), ("status", ["git", "status", "--short"]),
            ("cpu", ["sysctl", "machdep.cpu.brand_string", "hw.memsize", "hw.ncpu"]),
            ("system", ["system_profiler", "SPDisplaysDataType"]), ("rust", ["rustc", "-vV"]),
            ("os", ["sw_vers"]), ("swift", ["swiftc", "--version"]), ("ffmpeg", ["ffmpeg", "-version"]),
            ("recorder", ["swiftc", "-O", "-parse-as-library", "benchmarks/window.swift", "-o", out / "window"])):
        run(out, name, args)
    for training in (False, True):
        directory = out / ("training" if training else "default")
        directory.mkdir()
        gate(directory, training, regression, training_sample="synthetic-105")
    if regression:
        run(out, "fmt", ["cargo", "fmt", "--all", "--", "--check"])
        run(out, "diff", ["git", "diff", "--check"])
    with (ROOT / "target/admission-training/cargo-test.jsonl").open() as src:
        probe, = [Path(m["executable"]).resolve(strict=True) for m in map(json.loads, src)
                  if m.get("target", {}).get("name") == "verdict" and m.get("executable")]
    require(probe.is_relative_to(ROOT / "target/internal-training" / TARGET / "debug"), "probe path")
    binary = sha(probe)
    require(f"sha256={binary}" in (directory / "isolation.log").read_text(), "unscanned binary")
    (directory / "verdict.sha256").write_text(f"{binary}  {probe}\n")
    if pressure_only:
        run(out, "D", ["env", "PENSIEVE_RUN=D", f"PENSIEVE_NONCE={secrets.randbelow(2**32 - 1) + 1}", probe])
        files = {file: sha(out / file) for file in ("D.log", *PLATFORM)}
        (out / "pressure-manifest.json").write_text(json.dumps(dict(sources=sources(), files=files), indent=2))
        return out
    manifest = dict(sources=sources(), binary=binary, runs={},
                    platform={key: sha(out / key) for key in PLATFORM})
    for name in ORDER:
        require(sha(probe) == binary and sources() == manifest["sources"], "workload changed")
        print(f"{name} {out / name}", flush=True)
        manifest["runs"][name] = measure(out, probe, name)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    run(out, "controls", [sys.executable, "-B", "benchmarks/test_verdict.py", out])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--purpose", choices=["internal-training"])
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--pressure", action="store_true", help="separate offscreen refinement diagnostic")
    parser.add_argument("--windows", type=Path, help="compare pressure device and binary with a window archive")
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    if args.verify and args.regression:
        parser.error("--regression requires capture")
    if args.windows and not (args.verify and args.pressure):
        parser.error("--windows requires --verify and --pressure")
    folder = args.verify or capture(args.regression, args.pressure)
    data = json.dumps(pressure(folder, args.windows) if args.pressure else summarize(folder), indent=2, allow_nan=False)
    if not args.verify:
        (folder / "results.json").write_text(data + "\n")
    print(data)
