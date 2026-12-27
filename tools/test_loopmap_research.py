"""Five-view CPU controls. No owner key, installed solver or real job data."""
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

from check_deps import ROOT, require
from loopmap_npz import decode
from loopmap_research import TARGET, failures, quality, validate
from loopmap_stills import png


def plane(job, metric, value):
    # 116 distinct background tracks, motion 10 px/frame. The true point
    # at x=192 has a zero horizontal anchor ray for exact max comparisons.
    tracks = [[(j, x-10*j, 32) for j in range(5)] for x in range(117, 233)]
    poses = np.repeat(np.eye(4, dtype="<f4")[None], 5, axis=0)
    poses[:, 0, 3] = np.arange(5) * 1.25
    fx = 160.
    if metric == "median":
        poses[1:, 0, 3] += value / 8
    elif metric == "p95":
        poses[4, 0, 3] += value / 8
    elif metric == "maximum":
        # At Z=20, this produces exactly 10+value/4 px per frame.
        fx += value * 4
    k = np.tile(np.array([[fx, 0, 192], [0, 128, 128], [0, 0, 1]], dtype="<f4"), (5, 1, 1))
    z = np.full((5, 256, 384), fx / 8, dtype="<f4")
    if metric == "maximum":
        for j in range(5):
            z[j, 32, 192-j*10] = 20.
    elif metric == "relative":
        # Destination ray (0,-3/4,1) has norm 5/4. Divide by anchor Z=20.
        z[4, 32, 192] += 16 * value
    elif metric in ("count", "overlap"):
        # Complete four-endpoint losses, then a partial track. IDs must
        # remain stable even when the first several points disappear.
        for i in range(value):
            j, x, y = tracks[i//4][1+i%4]
            z[j, y, x] *= 2
        if metric == "overlap":
            z[0, 32, 117] = 40
    y, x = np.indices((256, 384))
    points = np.stack(((x-192)*z/fx + poses[:, 0, 3, None, None],
                       (y-128)*z/128, z), axis=-1).astype("<f4")
    images = np.zeros((5, 3, 256, 384), dtype="<f4")
    photos = {}
    (job / "images").mkdir(parents=True)
    for j in range(5):
        name = f"{j:03d}.png"
        color = (32+j, 74, 11)
        photos[name] = ((384, 256), color)
        images[j] = (np.array(color, dtype="<f4") / 255)[:, None, None]
        (job / "images" / name).write_bytes(png(np.broadcast_to(np.uint8(color), (256, 384, 3))))
    raw = io.BytesIO()
    np.savez_compressed(raw, frames=np.array(list(photos)), intrinsics=k, camera_to_world=poses,
                        images=images, depth=z, points=points, refinement_steps=8)
    request, data = decode(raw.getvalue(), photos, tracks, 384)
    return request, data, tracks


def quality_controls(out, probe):
    results = []
    for metric, limit, step in [("median", 3, .5), ("p95", 8, .5),
                                ("maximum", 12, .5), ("relative", .25, 1/256)]:
        for offset in (-1, 0, 1):
            value = limit + offset * step
            job = out / f"{metric}-{value}"
            request, arrays, matches = plane(job, metric, value)
            reason = ""
            try:
                validate(job, request, probe, arrays, matches, control=True)
            except ValueError as error:
                reason = str(error)
            want = "independent quality rejection: " + metric if offset > 0 and metric in ("median", "p95") else ""
            require(reason == want, f"{job.name}: expected {want!r}, got {reason!r}")
            metrics, report = json.loads((job / "independent.json").read_bytes())
            require(len(report) == 464 and metrics[metric] == value, f"{job.name}: wrong statistic")
            for i, j, _, _, err, relative in report:
                expected = {"median": value, "p95": value if j == 4 else 0.,
                            "maximum": value*j/4 if i == 75 else 0., "relative": 0.}[metric]
                require(abs(err-expected) < 1e-6, "wrong observation residual")
                if metric == "relative":
                    require(relative == (value if i == 115 and j == 4 else 0.), "wrong distance")
            rust = (job / "conversion.log").read_text()
            verdict = json.loads((job / "verdict.json").read_bytes())
            diagnostic = json.loads((job / "diagnosis.json").read_bytes())
            rejection = f"quality rejection: {metric}\n" if want else ""
            removed = int(offset > 0 and metric in ("maximum", "relative"))
            require(verdict["failed"] == ([metric] if want else []), "wrong aggregate reason")
            require(rust == rejection and verdict["rust_exit"] == (2 if rejection else 0)
                    and (verdict["rust_bytes"] == 0) == bool(rejection),
                    f"{job.name}: Rust limit or reason changed")
            require(len(diagnostic["violations"]) == removed, "wrong outlier count")
            candidate = job / "normalized.json"
            require(candidate.exists() == (not want), f"{job.name}: publication")
            if not want:
                scene = json.loads(candidate.read_bytes())
                require(len(scene["points"]) == 116 and scene["scale"] == "Unknown"
                        and scene["source_version"].startswith("synthetic-125/")
                        and sum(len(p["observations"]) for p in scene["points"]) == 580-removed,
                        "invalid successful candidate")
            results.append([job.name, metrics, reason, rust, verdict, candidate.exists()])
            (out / "quality.json").write_text(json.dumps(results, indent=1))
            print("quality", job.name, reason or "accepted", "rust", verdict["rust_exit"],
                  "published", candidate.exists(), flush=True)

    for n, count in [(10, 1), (100, 10), (99, 10), (464, 46), (464, 47)]:
        scores = quality([0.] * n, [.26] * count + [.25] * (n-count))
        require(bool(failures(scores)) == (count*10 > n), "integer boundary")
    for case, count in [("count", 46), ("count", 47), ("count", 464), ("overlap", 0)]:
        job = out / f"{case}-{count}"
        request, data, matches = plane(job, case, count)
        try:
            validate(job, request, probe, data, matches, control=True)
        except ValueError as error:
            require(count > 46 and str(error) == "independent quality rejection: outlier_rate", "outlier gate")
        scores = json.loads((job / "diagnosis.json").read_bytes())["quality"]
        verdict = json.loads((job / "verdict.json").read_bytes())
        target = job / "normalized.json"
        if case == "overlap":
            require([scores[k] for k in ("pixel_outliers", "spatial_outliers", "both", "outliers")] ==
                    [2, 4, 2, 4] and target.exists(), "overlap")
        elif count > 46:
            require(not target.exists() and verdict["rust_exit"] == 2 and verdict["rust_bytes"] == 0
                    and (job / "conversion.log").read_text().strip() == "quality rejection: outlier_rate",
                    "Rust outlier rejection")
        else:
            points = json.loads(target.read_bytes())["points"]
            require(len(points) == 105 and points[0]["id"] == 12
                    and [v["image_id"] for v in points[0]["observations"]] == [1, 4, 5], "filtered links")
        require(scores["held_out"] == 464 and scores["outliers"] == (count or 4), "full denominator")
    print("checked exact 10%, 46/464, 47/464, complete mismatch, overlap and sparse IDs")

    job = out / "interrupted"
    request, arrays, matches = plane(job, "median", 0.)
    with patch("os.fsync", side_effect=KeyboardInterrupt):
        try:
            validate(job, request, probe, arrays, matches, control=True)
        except KeyboardInterrupt:
            pass
        else:
            raise ValueError("candidate publication was not interrupted")
    require(not (job / "normalized.json").exists() and not list(job.glob(".candidate-*")),
            "partial candidate after interrupt")
    print("interrupted publication: no candidate or temporary file", flush=True)

    # Corrupt the actual passing response between Rust and the independent
    # verifier. Each altered candidate must fail for its own reason.
    passing = (out / "median-3.0/normalized.json").read_bytes()
    scores = json.loads((out / "median-3.0/diagnosis.json").read_bytes())["quality"]
    original_request, original_arrays, matches = plane(out / "source-control", "median", 3.)
    for case_id, (path, wrong, cause) in enumerate([
        (("source_version",), "real", "provenance"),
        (("images", 4, "original", "path"), "images/000.png", "mapping"),
        (("cameras", 2, "calibration", "parameters", 2), 192., "pixel centers"),
        (("frames", 2, "world_to_camera", "translation", 0), 0., "pose"),
        (("points", 115, "error_px"), 0., "point"),
        (("points", 115, "observations", 4, "image_id"), 3, "links"),
        (("frames", 3, "world_to_camera", "rotation_wxyz"), [0., 0., 0., 0.], "pose"),
    ]):
        job = out / f"altered-{case_id}-{cause}"
        job.mkdir()
        data = obj = json.loads(passing)
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = wrong
        response = subprocess.CompletedProcess([], 0, json.dumps([scores, data]).encode(), b"")
        with patch("loopmap_research.subprocess.run", return_value=response):
            try:
                validate(job, original_request, probe, original_arrays, matches, control=True)
            except ValueError as error:
                require(str(error) == cause, "incorrect candidate rejection")
            else:
                raise ValueError("accepted altered candidate")
        require(not (job / "normalized.json").exists(), "published altered candidate")
    valid = json.dumps([scores, json.loads(passing)]).encode()
    forged = json.dumps([scores | {"inliers": 463}, json.loads(passing)]).encode()
    for case, response, reason in [
        ("timeout", subprocess.TimeoutExpired("control", 30, output=valid), "Rust conversion timed out"),
        ("exit", subprocess.CompletedProcess([], 23, valid, b""), "Rust conversion rejected"),
        ("truncated", subprocess.CompletedProcess([], 0, valid[:-1], b""), None),
        ("counts", subprocess.CompletedProcess([], 0, forged, b""), "quality counts"),
    ]:
        job = out / ("conversion-" + case)
        job.mkdir()
        with patch("loopmap_research.subprocess.run", side_effect=[response]):
            try:
                validate(job, original_request, probe, original_arrays, matches, control=True)
            except ValueError as error:
                require(isinstance(error, json.JSONDecodeError) if reason is None else str(error) == reason,
                        "wrong conversion failure")
            else:
                raise ValueError("accepted invalid conversion")
        require(not (job / "normalized.json").exists(), "published incomplete or failed result")
    print("rejected altered candidates, invalid counts, partial outputs, timeout and nonzero exit", flush=True)


def cancellation_fixture():
    cmd = ["cargo", "test", "--offline", "--locked", "--target", TARGET,
           "-p", "pensieve-application", "--lib", "--no-run", "--message-format=json"]
    # Capture cold-build progress here. Otherwise a full stderr pipe could
    # block the parent waiting for the first readiness line.
    meta = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True).stdout
    binary, = [Path(m["executable"]).resolve(strict=True) for m in map(json.loads, meta.splitlines())
               if m.get("target", {}).get("name") == "pensieve_application" and m.get("executable")]
    require(binary.is_relative_to(ROOT / "target" / TARGET / "debug"), "unexpected test executable")
    directory = ROOT / "target/125/controls"
    directory.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="cancel-", dir=directory))
    return job, [binary, "--ignored", "--nocapture", "--exact",
                 "external::tests::loopmap_owner_disconnect"]


def cancellation_control(out):
    command = [sys.executable, "-B", "tools/loopmap_research.py", "--cancel-control"]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as parent:
        job = Path(parent.stdout.readline().decode().strip())
        require(job.parent == out.parent and job.name.startswith("cancel-"), "wrong test root")
        log = job / "process.log"
        deadline = time.monotonic() + 12
        while parent.poll() is None and time.monotonic() < deadline:
            ready = re.search(r"tree=(\d+) (\d+) (\d+)", log.read_text()) if log.exists() else None
            if ready:
                break
            time.sleep(.02)
        else:
            raise ValueError("owner cancellation fixture did not start")
        parent.send_signal(signal.SIGINT)
        output, errors = parent.communicate(timeout=20)
        (out / "cancel.log").write_bytes(errors + log.read_bytes())
        require(parent.returncode == 130 and not output and b"Traceback" not in errors, "CLI cancellation")
    require("owner cancelled, process group absent, workspace absent" in log.read_text()
            and list(job.iterdir()) == [log], "owner cleanup")
    for pid in map(int, ready.groups()):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        raise ValueError("surviving child")
    print("CLI SIGINT exit 130, isolated process group reaped, no candidate or workspace", flush=True)
