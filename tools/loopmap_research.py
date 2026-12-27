"""Private one-shot #125 run. Never accepts an executable, model or result path."""
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import runpy
import numpy as np

from check_deps import ROOT, require
from check_pose_tools import research_review, unique
from loopmap_npz import decode
from loopmap_stills import prepare
from loopmap_truth import audit, truth
from recheck_colmap import build

guard = SimpleNamespace(**runpy.run_path(str(ROOT / "crates/pensieve-application/src/external/loopmap.py")))

PRIVATE = ROOT / "target/125/R2/private"
TARGET = "aarch64-apple-darwin"


def driver(out):
    log = subprocess.check_output(["cargo", "build", "--offline", "--locked", "--target", TARGET,
                                   "-p", "pensieve-application", "--message-format=json"], cwd=ROOT)
    (out / "driver.jsonl").write_bytes(log)
    rows = list(map(json.loads, log.splitlines()))
    base = ROOT / "target" / TARGET / "debug"
    binary = out / "job"
    args = ["rustc", "--edition=2024", "-Dwarnings", "tools/loopmap_job.rs", "-o", binary]
    for directory in sorted({Path(f).parent for row in rows for f in row.get("filenames", [])}):
        require(directory.resolve(strict=True).is_relative_to(ROOT / "target"), "unexpected library")
        args.extend(["-L", f"dependency={directory}"])
    for name in ("pensieve_application", "pensieve_core", "pensieve_reconstruction", "sha2"):
        lib, = [Path(f) for row in rows if row.get("target", {}).get("name") == name
                for f in row["filenames"] if f.endswith(".rlib")]
        require(lib.resolve(strict=True).is_relative_to(base), "unexpected library")
        args.extend(["--extern", f"{name}={lib}"])
    subprocess.run(args, check=True, cwd=ROOT)
    return binary


def bound(raw, job):
    header, data = raw.split(b"\n", 1)
    length, launch_hash, output_hash, pair_hash = header.decode("ascii").split()
    n = int(length)
    require(0 < n <= 32768 and 0 < len(data)-n <= 20*1024**2, "invalid length")
    info, payload = data[:n], data[n:]
    require(sha256(info).hexdigest() == launch_hash and sha256(payload).hexdigest() == output_hash
            and sha256(data).hexdigest() == pair_hash,
            "digest mismatch")
    record = json.loads(info, object_pairs_hook=unique)
    require(record.keys() == {"job", "pins", "frames", "matches", "env", "argv"}
            and record["job"] == job.name and record["pins"] == guard.PINS
            and record["frames"] == guard.FRAMES and record["matches"] == guard.MATCHES, "job mismatch")
    work = Path(record["env"]["HOME"])
    require(record["argv"] == guard.command(job, work) and record["env"] == guard.environment(work)
            and not work.exists(), "launch mismatch or cleanup failed")
    return info, payload


def launch(command, job, local):
    """Keep the owner pipe open until completion. EOF cancels the #121 token."""
    read_fd, write_fd = os.pipe()
    child = None
    with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb", buffering=0) as owner, \
            (job / "process.log").open("xb") as log:
        try:
            require(len(local) == 32 and owner.write(local) == 32, "owner permission")
            child = subprocess.Popen(command, cwd=job, stdin=reader, stdout=subprocess.PIPE,
                                     stderr=log, start_new_session=True)
            output, _ = child.communicate()
        finally:
            owner.close()
            if child is not None and child.poll() is None:
                # Preserve the supervisor so it can reap the separate solver
                # group and drop its private workspace even on Ctrl-C.
                child.communicate()
    require(child.returncode == 0, "private job failed, inspect local process log")
    return output


def cli(action):
    def interrupt(*_):
        # A second terminal signal must not interrupt supervisor cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        action()
    except KeyboardInterrupt:
        sys.exit(130)


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["--cancel-control"]:
        # Built-in test fixture only, no path, credentials or model.
        from test_loopmap_research import cancellation_fixture
        job, command = cancellation_fixture()
        print(job, flush=True)
        launch(command, job, bytes(32))
        raise ValueError("expected user cancellation")
    require(sys.argv[1:] == ["--personal-offline"], "explicit scope required")
    authority = PRIVATE / "authority"
    require(PRIVATE.resolve() == PRIVATE and PRIVATE.stat().st_mode & 0o077 == 0, "private root")
    guard.owner(authority)
    local = authority.read_bytes()
    research_review("invoke", local)
    research_review("format", local)
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "dirty source")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
    job = PRIVATE / ("job-" + secrets.token_hex(16))
    job.mkdir(mode=0o700)
    (job / "revision.txt").write_bytes(revision)
    frames, matches = prepare(job)
    truth(matches)
    guard.preflight(job, guard.inventory())
    isolation(job)
    launcher = driver(job)
    probe = build(job, "tools/loopmap_probe.rs", ("serde_json",))
    print("private preflight passed", flush=True)
    raw = launch([launcher, job], job, local)
    research_review("format", local)
    guard.owner(authority)
    guard.inputs(job)
    info, payload = bound(raw, job)
    (job / "launch.json").write_bytes(info)
    (job / "scene.npz").write_bytes(payload)
    (job / "receipt").write_bytes(raw.split(b"\n", 1)[0])
    print("same-job receipt verified", flush=True)
    photos = {f"{i:03d}.png": ((384, 256), frame) for i, frame in enumerate(frames)}
    request, data = decode(payload, photos, matches, 384)
    validate(job, request, probe, data, matches)


def isolation(job):
    with tempfile.TemporaryDirectory(dir=job) as folder:
        work = Path(folder)
        args = guard.command(job, work)
        snippet = """
import errno, os, socket, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
def denied(f):
    try:
        f()
    except PermissionError as e:
        if e.errno == errno.EPERM: return
    raise ValueError("isolation")
denied(lambda: socket.socket().connect(("127.0.0.1", 1)))
denied(lambda: Path("../frames.json").read_bytes())
denied(lambda: Path("../images/000.png").open("ab"))
denied(lambda: Path("../escape").touch())
Path("ok").touch()
import torch, numpy, PIL, safetensors
if torch.ones(1).device.type != "cpu": raise ValueError("backend")
print("offline, readonly, confined, CPU", torch.__version__, numpy.__version__, PIL.__version__)
"""
        run = subprocess.run(args[:args.index(guard.BOOT)] + [snippet, str(guard.SITE)],
                             cwd=work, env=guard.environment(work), timeout=90,
                             capture_output=True)
        (job / "isolation.log").write_bytes(run.stdout + run.stderr)
        require(run.returncode == 0 and run.stdout.startswith(b"offline, readonly, confined, CPU")
                and (work / "ok").is_file(), "isolation failed")


def publish(job, payload):
    # No visible partial manifest and no silent replacement of an old result.
    with tempfile.NamedTemporaryFile(dir=job, prefix=".candidate-") as stage:
        require(stage.write(payload) == len(payload), "short candidate write")
        stage.flush()
        os.fsync(stage.fileno())
        os.link(stage.name, job / "normalized.json")


def quality(errors, distances):
    n = len(errors)
    require(n > 0 and n == len(distances) and np.isfinite([errors, distances]).all()
            and min(errors) >= 0 and min(distances) >= 0, "invalid cross-view errors")
    pixel, spatial = np.asarray(errors) > 12, np.asarray(distances) > .25
    count = int((pixel | spatial).sum())
    return dict(held_out=n, inliers=n-count, inlier_rate=(n-count)/n, outliers=count, outlier_rate=count/n,
                pixel_outliers=int(pixel.sum()), spatial_outliers=int(spatial.sum()), both=int((pixel & spatial).sum()),
                median=float(np.median(errors)), p95=float(np.percentile(errors, 95, method="linear")),
                maximum=max(errors), relative_median=float(np.median(distances)),
                relative_p95=float(np.percentile(distances, 95, method="linear")), relative=max(distances))


def failures(metrics):
    failed = [key for key, limit in (("median", 3), ("p95", 8)) if metrics[key] > limit]
    if metrics["outliers"] * 10 > metrics["held_out"]:
        failed.append("outlier_rate")
    return failed


def validate(job, request, probe, data, matches, *, control=False, slots=(0, 1, 2, 3, 4)):
    # Physical track order is independent of the native NPZ camera slots.
    require(tuple(slots) in ((0, 1, 2, 3, 4), (2, 1, 0, 3, 4)), "slot mapping")
    require(len(matches) == len(request["tracks"]) == 116 and len(request["views"]) == 5
            and request["grid"] == [384, 256], "unreviewed geometry")
    if not control:
        guard.owner(PRIVATE / "authority")
        research_review("format", (PRIVATE / "authority").read_bytes())
        require(sha256(json.dumps(matches).encode()).hexdigest() == guard.MATCHES, "fixed matches")
    for j, view in enumerate(request["views"]):
        require(view["intrinsics"] == data["intrinsics"][j].tolist()
                and view["camera_to_world"] == data["camera_to_world"][j].tolist()
                and view["name"] == data["frames"][j], "camera binding")
    report, errors, distances = [], [], []
    for i, track in enumerate(request["tracks"]):
        require(len(track) == len(matches[i]) == 5, "incomplete track")
        world = np.array(track[0]["xyz"] + [1.])
        for physical, item in enumerate(track):
            j = item["view"]
            require(j == slots[physical] and list(matches[i][physical]) == [physical, *item["pixel"]],
                    "physical correspondence")
            x, y = item["pixel"]
            require(0 <= x < 384 and 0 <= y < 256 and item["xyz"] == data["points"][j, y, x].tolist()
                    and item["rgb"] == np.rint(data["images"][j, :, y, x]*255).astype(int).tolist(), "sample binding")
            if physical == 0:
                continue
            view = request["views"][j]
            p = np.linalg.solve(view["camera_to_world"], world)
            require(p[2] > 0 and np.isfinite(p).all(), "cheirality")
            xy = np.array(view["intrinsics"]) @ p[:3] / p[2]
            error = float(np.linalg.norm(xy[:2] - item["pixel"]))
            distance = float(np.linalg.norm(world[:3] - item["xyz"]) / p[2])
            errors.append(error)
            distances.append(distance)
            report.append([i, physical, item["pixel"], xy[:2].tolist(), error, distance])
    require(len(errors) == 464, "cross-view count")
    scores = quality(errors, distances)
    metrics = dict(views=5, tracks=116, **scores)
    (job / "independent.json").write_text(json.dumps([metrics, report], allow_nan=False))
    diagnostic = audit(matches, data, report, slots=slots)
    diagnostic["quality"] = scores
    require(len(diagnostic["violations"]) == scores["outliers"], "outlier disagreement")
    (job / "diagnosis.json").write_text(json.dumps(diagnostic, allow_nan=False))
    if not control:
        print(json.dumps(metrics, allow_nan=False), flush=True)
    local = b"" if control else (PRIVATE / "authority").read_bytes()
    mode = "research-control" if control else "personal"
    failed = failures(scores)
    try:
        run = subprocess.run([probe, mode, job], cwd=job, env={"PATH": ""},
                             input=local + json.dumps(request, allow_nan=False).encode(),
                             capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        (job / "verdict.json").write_text(json.dumps(dict(failed=failed + ["conversion_timeout"])))
        raise ValueError("Rust conversion timed out") from error
    (job / "conversion.log").write_bytes(run.stderr)
    reasons = failed or (["conversion"] if run.returncode or run.stderr else [])
    verdict = dict(failed=reasons, rust_exit=run.returncode, rust_bytes=len(run.stdout))
    (job / "verdict.json").write_text(json.dumps(verdict))
    require(not failed, "independent quality rejection: " + ", ".join(failed))
    require(run.returncode == 0 and not run.stderr, "Rust conversion rejected")
    rust, manifest = json.loads(run.stdout, object_pairs_hook=unique)
    require(rust.keys() == scores.keys(), "quality fields")
    for key, value in scores.items():
        if type(value) is int or key.endswith("_rate"):
            require(type(rust[key]) is type(value) and rust[key] == value, "quality counts")
        else:
            tolerance = 1e-5 if key.startswith("relative") else 1e-3
            require(abs(rust[key]-value) < tolerance, "quality disagreement")
    source_version = ("synthetic-125/loopmap-infer-1.0.0/steps-8" if control else
                      "loopmap-infer-1.0.0/551a64e4ec9ec6f1b6e22516589888ed719cee05/cpu/steps-8")
    require(manifest.keys() == {"version", "source", "source_version", "world_frame", "scale",
                                "images", "cameras", "frames", "points"}
            and type(manifest["version"]) is int and manifest["version"] == 1 and manifest["source"] == "LoopMap"
            and manifest["source_version"] == source_version
            and manifest["world_frame"] == "RightHandedXRightYDownZForward"
            and manifest["scale"] == "Unknown", "provenance")
    for i, (view, camera, frame, image) in enumerate(zip(request["views"], manifest["cameras"],
                                                         manifest["frames"], manifest["images"], strict=True)):
        require(image["id"] == camera["id"] == frame["camera_id"] == frame["image_id"] == i+1
                and image["original"] == dict(path="images/"+view["name"], width=384, height=256)
                and image["mask"] is None, "mapping")
        k = np.array(view["intrinsics"])
        require(camera["calibration"] == dict(width=384, height=256, model="PINHOLE",
                parameters=[k[0, 0], k[1, 1], k[0, 2]+.5, k[1, 2]+.5]), "pixel centers")
        pose = frame["world_to_camera"]
        w, x, y, z = pose["rotation_wxyz"]
        rotation = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
        require(abs(w*w+x*x+y*y+z*z-1) <= 1e-8
                and np.allclose(np.column_stack((rotation, pose["translation"])),
                            np.linalg.inv(view["camera_to_world"])[:3], rtol=0, atol=1e-5), "pose")
    # Check the exact survivors independently, including tracks losing every destination.
    indices = [0] * 5
    retained = []
    for i, track in enumerate(request["tracks"]):
        keep = [r[1] for r in report[4*i:4*i+4] if r[4] <= 12 and r[5] <= .25]
        if keep:
            retained.append((i, track, [0, *keep]))
    require(len(retained) >= 32 and len(manifest["points"]) == len(retained), "retained support")
    for (i, track, keep), point in zip(retained, manifest["points"], strict=True):
        rms = np.sqrt(sum(errors[4*i+j-1]**2 for j in keep[1:])/len(keep))
        require(abs(point["error_px"] - rms) < 1e-3 and point["id"] == i+1
                and point["xyz"] == track[0]["xyz"] and point["rgb"] == track[0]["rgb"], "point")
        require(len(point["observations"]) == len(keep), "retained observations")
        for physical, obs in zip(keep, point["observations"], strict=True):
            j = slots[physical]
            index = indices[j]
            require(obs == dict(image_id=j+1, keypoint_index=index)
                    and manifest["images"][j]["keypoints"][index] == [p+.5 for p in track[physical]["pixel"]], "links")
            indices[j] += 1
    require(indices == [len(image["keypoints"]) for image in manifest["images"]]
            and min(indices) > 0 and sum(indices) == scores["inliers"] + len(retained), "orphan links")
    summary = dict(**metrics, retained_tracks=len(retained), removed_tracks=116-len(retained),
                   observations=sum(indices), observations_by_slot=indices, physical_to_slot=slots)
    (job / "quality.json").write_text(json.dumps(summary, allow_nan=False))
    publish(job, json.dumps(manifest, allow_nan=False, separators=(",", ":")).encode())
    if not control:
        print("PASS private conversion and independent cross-view checks")


if __name__ == "__main__":
    cli(main)
