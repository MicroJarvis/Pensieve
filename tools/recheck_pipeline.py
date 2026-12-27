"""#137. Offline stereo controls. No checkpoint, private photos or prior solves."""
import json
import math
import os
import runpy
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def solve(folder, path):
    """Recover a frontoparallel plane from rectified, unit-baseline photos."""
    paths = sorted(folder.glob("*.png"))
    frames = [np.array(Image.open(p)) for p in paths]
    h, w, _ = frames[0].shape
    shifts = [0]
    for frame in frames[1:]:
        errors = [np.abs(frames[0][:, i:].astype(float) - frame[:, :-i]).mean()
                  for i in range(1, 40)]
        assert min(errors) < 0.01
        shifts.append(1 + int(np.argmin(errors)))
    print("stereo disparities", shifts)
    z = w / shifts[1]
    views = [dict(name=p.name, size=[w, h], intrinsics=[[w, 0, w/2], [0, w, h/2], [0, 0, 1]],
                  camera_to_world=[[1, 0, 0, d/shifts[1]], [0, 1, 0, 0],
                                   [0, 0, 1, 0], [0, 0, 0, 1]])
             for d, p in zip(shifts, paths)]
    tracks = []
    for y in range(10, h, 14):
        for x in range(40, w, 14):
            tracks.append([dict(view=i, pixel=[x-d, y],
                                xyz=[(x-w/2)*z/w, (y-h/2)*z/w, z],
                                rgb=frames[i][y, x-d].tolist())
                           for i, d in enumerate(shifts)])
    path.write_text(json.dumps(dict(grid=[w, h], views=views, tracks=tracks)))


def fixture(root):
    photos = root / "photo set"
    photos.mkdir(parents=True)
    y, x = np.mgrid[:256, :416]
    rgb = np.stack([x % 256, y, (x*9+y*3) % 256], axis=2).astype(np.uint8)
    for i in range(3):
        Image.fromarray(rgb[:, i*12:384+i*12]).save(photos / f"图 {i}.png")
    script = root / "solver"
    script.write_text(f"#!{sys.executable}\n" + Path(__file__).read_text())
    script.chmod(0o700)
    config = dict(photos=str(photos), output_dir=str(root / "run"), steps=3,
                  export_path="cloud.ply")
    (root / "job.json").write_text(json.dumps(config))
    return config


def check_ply(job):
    file = Path(job["export"])
    header, rows = file.read_bytes().split(b"end_header\n", 1)
    version = job["version"]
    assert version["data"] == job["step"]
    assert f'asset={version["asset"]} topology=0 data={job["step"]}'.encode() in header
    assert header.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert f'element vertex {job["points"]}\n'.encode() in header
    fields = [s.split()[-1] for s in header.decode().splitlines() if s.startswith("property float")]
    assert fields == (["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity"] +
                      [f"rot_{i}" for i in range(4)] + [f"f_dc_{i}" for i in range(3)])
    assert len(rows) == job["points"] * 56
    decoded = np.array(list(struct.iter_unpack("<14f", rows)))
    assert np.isfinite(decoded).all()
    assert np.allclose(np.linalg.norm(decoded[:, 7:11], axis=1), 1, atol=1e-5)
    assert np.any(decoded[:, 6] != 0), "optimizer did not update opacity"
    assert math.isfinite(job["loss"])
    archive = json.loads(Path(job["archive"]).read_text())
    assert archive["snapshot_before"] == archive["snapshot_after"]
    snap = archive["snapshot_before"]
    assert snap["point_version"] == version and snap["session_id"] > 0
    assert snap["training_step"] == snap["revision"] == job["step"] == snap["optimizer_generation"]
    assert snap["parameter_digest"] and archive["snapshot_unchanged"]
    assert archive["config"]["external"]["inspection"] == job["inspection"]
    assert archive["summary"] == job["evaluation"]
    assert archive["summary"]["per_view"][0]["id"] == 3
    lpips = archive["summary"]["licenses"]["LPIPS"]
    assert not lpips["available"] and lpips["reason"]
    return decoded


def check_adapter(folder):
    # Exercise the same dense-to-sparse adapter without private weights.
    adapter = Path(__file__).resolve().parents[1] / "crates/pensieve-application/src/pipeline/loopmap_local.py"
    convert = runpy.run_path(str(adapter))["samples"]
    paths = sorted(folder.glob("*.png"))
    result = convert(paths, dense_arrays(), 384, 256)
    assert {s["view"] for t in result["tracks"] for s in t} == {0, 1, 2}
    for a, b in result["tracks"]:
        assert a["pixel"][0] == b["pixel"][0] + 12 and a["pixel"][1] == b["pixel"][1]
        assert a["rgb"] == b["rgb"]
    print("PASS local dense adapter, synthetic tracks", len(result["tracks"]))
    return len(result["tracks"])


def dense_arrays():
    y, x = np.mgrid[:256, :384]
    xyz = [np.stack([(x-192)/12+i, (y-128)/12, np.full_like(y, 32)], axis=2)
           for i in range(3)]
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0, 1, 2]
    arrays = dict(points=np.array(xyz), camera_to_world=poses,
                  intrinsics=np.array([[[384, 0, 192], [0, 384, 128], [0, 0, 1]]] * 3))
    return arrays


def stub_install(home):
    """Exercise process launch and the full adapter with synthetic inference."""
    python = home / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (home / "model.safetensors").touch()
    package = home / "repo/loopmap"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "inference.py").write_text(f"""
import runpy
from types import SimpleNamespace
def load_images(paths, *, long_side, resize_policy):
    assert len(paths) == 3 and long_side == 384 and resize_policy == 'strict'
    return paths
class LoopMapper:
    @classmethod
    def from_checkpoint(cls, path, *, device, accelerate, memory_efficient):
        assert path.is_file() and device == 'cpu' and accelerate == memory_efficient == 'off'
        print("synthetic install", path.parent)
        return cls()
    def loop(self, paths, *, max_steps, adaptive_stopping):
        assert max_steps == 8 and adaptive_stopping is False and len(paths) == 3
        return SimpleNamespace(primary=SimpleNamespace(
            to_numpy=runpy.run_path({str(Path(__file__).resolve())!r})['dense_arrays']))
""")


def isolation(root, job, invoke):
    """Keep invalid numbers intact and check ownership of both publications."""
    rejected = job("rejected", steps=1)
    photos = rejected["photos"]

    def positional(target):
        return [photos, target, 1, "cloud.ply", None]

    seq = positional(rejected["output_dir"])
    for value, name in [(seq, "positional"), (False, "scalar")]:
        refusal = invoke(name, "run", value, 1)["jobs"][0]
        assert refusal["stage"] == "config" and "job JSON object" in refusal["reason"]
        assert refusal["solver"] is None and not (root / "rejected").exists()

    text = json.dumps(rejected)
    deep = "[" * 135 + "1" + "]" * 135
    for case, middle in [
        ("overflow", text.replace('"steps": 1', '"steps": 1e400')),
        ("deep", deep),
        ("deep-field", text.replace('"steps": 1', '"steps": ' + deep)),
        ("wrong-type", json.dumps(dict(rejected, steps="1"))),
        ("sequence", json.dumps(seq)),
        ("stolen", json.dumps(positional(str(root / "stolen-after")))),
        ("duplicate", text.replace('"steps": 1', '"steps": 0, "steps": 1')),
    ]:
        first, last = job(case + "-before", steps=2), job(case + "-after", steps=3)
        raw = '{"jobs":[' + json.dumps(first) + ',' + middle + ',' + json.dumps(last) + ']}'
        result = invoke(case, "batch", raw, 1)
        assert (result["succeeded"], result["failed"], result["cancelled"]) == (2, 1, 0)
        entries = result["jobs"]
        assert [e["index"] for e in entries] == [0, 1, 2]
        assert [e["status"] for e in entries] == ["succeeded", "failed", "succeeded"]
        bad = entries[1]
        assert bad["reason"] and bad["stage"] == "config" and bad["step"] == 0
        assert all(bad[k] is None for k in ("solver", "version", "export", "archive"))
        assert not (root / "rejected").exists()
        for row, expected in [(entries[0], first), (entries[2], last)]:
            for key in ("photos", "output_dir"):
                assert row[key] == expected[key] and row[key]
            assert row["step"] == expected["steps"] and row["version"]["asset"] == row["index"] + 1
            folder = Path(expected["output_dir"])
            assert Path(row["export"]) == folder / "cloud.ply"
            assert Path(row["archive"]) == folder / "evaluation.json"
            saved = json.loads(Path(row["archive"]).read_text())["config"]["external"]["job"]
            assert saved == {
                **expected,
                "cancel_file": None,
                "sog_path": expected.get("sog_path"),
                "sog_version": expected.get("sog_version"),
            }
            assert len(check_ply(row)) == 450
        print("PASS isolation", case, "exit=1 steps=2,0,3 final asset=3", bad["reason"])

    prefix = '{"jobs":[' + json.dumps(rejected)
    for case, raw in [("truncated", prefix), ("trailing", prefix + ']}x'),
                      ("syntax", prefix + ',{"steps":1e}]}'), ("empty", '{"jobs":[]}'),
                      ("oversized-count", prefix + ',null' * 4096 + ']}')]:
        error = invoke(case, "batch", raw, 1)
        assert error["code"] == "config" and "jobs" not in error and error["message"]
        assert not (root / "rejected").exists()
    print("PASS malformed and oversized envelopes rejected before execution")


def discovery(root, job, invoke, flags, env, dense_points):
    # Launch the compiled Metal probe directly to isolate HOME from Cargo.
    build = subprocess.run(["cargo", "test", "-p", "pensieve-studio", "--test", "metal",
                            *flags, "--no-run", "--message-format=json-render-diagnostics"],
                           stdout=subprocess.PIPE, check=True, env=env)
    metal, = [a["executable"] for a in map(json.loads, build.stdout.splitlines())
              if a.get("executable") and a["target"]["name"] == "metal"]
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        default = home / "Projects/loopmap-local"
        explicit = home / "chosen"
        for case, override, message in [
            ("missing", None, "~/Projects/loopmap-local"),
            ("default", None, None),
            ("invalid", home / "absent", "model.safetensors"),
            ("explicit", explicit, None),
        ]:
            if case == "default":
                stub_install(default)
            if case == "explicit":
                stub_install(explicit)
            options = dict(HOME=tmp, PENSIEVE_LOOPMAP_SOLVER=None,
                           PENSIEVE_LOOPMAP_HOME=str(override) if override else None)
            name = "home-" + case
            cli = invoke(name, "run", job(name, steps=1), int(bool(message)), **options)["jobs"][0]
            studio = "studio-" + case
            (root / f"{studio}.json").write_text(json.dumps(job(studio, steps=1)))
            child = {k: v for k, v in {**env, **options}.items() if v is not None}
            probe = subprocess.run([metal], env=dict(child, PENSIEVE_METAL="pipeline-home",
                                   PENSIEVE_PIPELINE_TEST=str(root), PENSIEVE_DISCOVERY_CASE=case),
                                   capture_output=True, timeout=120)
            (root / f"{studio}.stderr").write_bytes(probe.stderr)
            (root / f"{studio}.stdout").write_bytes(probe.stdout)
            assert probe.returncode == 0, (case, probe.stderr[-2000:])
            assert f"PASS Studio loopmap-local {case}".encode() in probe.stderr
            if message:
                assert message in cli["reason"] and "PENSIEVE_LOOPMAP_HOME" in cli["reason"]
                assert not (root / name).exists() and not (root / studio).exists()
            else:
                desktop = json.loads((root / f"{studio}-result.json").read_text())
                for item, run in [(cli, name), (desktop, studio)]:
                    assert item["solver"] == "loopmap-local" and item["points"] == dense_points
                    assert f"synthetic install {override or default}" in (root / f"{run}.stderr").read_text()
                    check_ply(item)
            print("PASS Studio and CLI loopmap-local", case, "with synthetic installation")


def recheck(profile, root):
    assert profile in ("debug", "release")
    root = root.resolve()
    config = fixture(root)
    dense_points = check_adapter(Path(config["photos"]))
    studio = dict(
        config,
        output_dir=str(root / "studio"),
        export_path="cloud.ply",
        sog_path="cloud.sog",
        sog_version=3,
    )
    (root / "studio.json").write_text(json.dumps(studio))
    flags = ["--locked", "--offline"] + (["--release"] if profile == "release" else [])
    # An injected solver must win even when an installation is also configured.
    env = dict(os.environ, PENSIEVE_LOOPMAP_SOLVER=str(root / "solver"),
               PENSIEVE_LOOPMAP_HOME=str(root / "unused-install"))
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PENSIEVE_METAL"):
        env.pop(key, None)
    subprocess.run(["cargo", "build", "-p", "pensieve-cli", *flags], check=True, env=env)
    cli = Path(env.get("CARGO_TARGET_DIR", "target")) / profile / "pensieve-cli"

    def invoke(name, command, payload, code=0, **extra):
        if command == "render":
            args = [command, payload, "--camera", "23", "12", "1", "--size", "128", "96",
                    "--output", root / "render.png"]
        elif command == "inspect":
            args = [command, payload]
        else:
            path = root / f"{name}.json"
            path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
            args = [command, "--config", path]
        print(name, *args, flush=True)
        child = {k: v for k, v in {**env, **extra}.items() if v is not None}
        result = subprocess.run([cli, *args], env=child, capture_output=True,
                                timeout=120)
        (root / f"{name}.stderr").write_bytes(result.stderr)
        (root / f"{name}.stdout").write_bytes(result.stdout)
        (root / f"{name}.exit").write_text(str(result.returncode) + "\n")
        assert result.returncode == code, (result.returncode, result.stdout, result.stderr[-1024:])
        assert len(result.stdout.splitlines()) == 1
        data = json.loads(result.stdout)
        if data.get("code") == "config":
            assert code == 1 and data["status"] == "error"
            return data
        assert data["command"] == command
        if command in ("run", "batch"):
            assert data["exit_code"] == code
        return data

    single = invoke("job", "run", config)["jobs"][0]
    assert single["status"] == "succeeded" and single["step"] == 3
    assert single["solver"] == "injected"
    assert "stereo disparities" in (root / "job.stderr").read_text()
    subprocess.run(["cargo", "test", "-p", "pensieve-studio", "--test", "metal", *flags],
                   env=dict(env, PENSIEVE_METAL="pipeline", PENSIEVE_PIPELINE_TEST=str(root)),
                   check=True, timeout=900)
    desktop = json.loads((root / "studio-result.json").read_text())
    stopped = json.loads((root / "stop-result.json").read_text())
    assert stopped["status"] == "stopped" and 0 < stopped["step"] < 10000
    for field in ("inspection", "status", "points", "step", "version"):
        assert single[field] == desktop[field], field
    # Metal parallel reductions and depth ties need not be bit-reproducible.
    assert abs(single["loss"] - desktop["loss"]) < 0.005
    for metric, tolerance in [("PSNR", 0.2), ("SSIM", 0.01)]:
        a, b = [j["evaluation"]["metrics"][metric]["value"]["value"] for j in (single, desktop)]
        print(metric, a, b)
        assert abs(a-b) < tolerance
    cli_rows, studio_rows = check_ply(single), check_ply(desktop)
    # Compare physical quantities. All 450 centers have identical initial
    # depth. Equal-depth raster ordering can change individual gradients.
    # Enforce both a worst-case bound and a much tighter population mean.
    def compare(field, a, b, maximum, mean):
        error = np.abs(a-b)
        print(field, "max", error.max(), "mean", error.mean())
        assert error.max() < maximum and error.mean() < mean
    compare("xyz", cli_rows[:, :3], studio_rows[:, :3], 0.001, 0.0001)
    compare("scale", np.exp(cli_rows[:, 3:6]), np.exp(studio_rows[:, 3:6]), 0.03, 0.002)
    compare("alpha", 1/(1+np.exp(-cli_rows[:, 6])), 1/(1+np.exp(-studio_rows[:, 6])), 0.02, 0.001)
    compare("rotation", cli_rows[:, 7:11], studio_rows[:, 7:11], 0.01, 0.003)
    compare("DC", cli_rows[:, 11:], studio_rows[:, 11:], 0.01, 0.001)

    def job(name, **options):
        return {**config, "output_dir": str(root / name), **options}

    isolation(root, job, invoke)
    discovery(root, job, invoke, flags, env, dense_points)
    bad = job("bad", photos=str(root / "absent"))
    batch = invoke("batch", "batch", {"jobs": [job("first"), bad, job("last")]}, 1)
    assert [j["index"] for j in batch["jobs"]] == [0, 1, 2]
    assert [j["status"] for j in batch["jobs"]] == ["succeeded", "failed", "succeeded"]
    assert batch["succeeded"] == 2 and batch["failed"] == 1 and batch["cancelled"] == 0
    assert batch["jobs"][1]["reason"] and not (root / "bad").exists()
    for name, entry in zip(["cli", "desktop", "stopped", "first", "last"],
                           [single, desktop, stopped, batch["jobs"][0], batch["jobs"][2]]):
        rows = check_ply(entry)
        meta = invoke("inspect-" + name, "inspect", entry["export"])
        assert meta["points"] == len(rows) == 450
        assert np.allclose(meta["bounds"]["min"], rows[:, :3].min(0))
        assert np.allclose(meta["bounds"]["max"], rows[:, :3].max(0))

    invoke("render", "render", desktop["export"])
    pixels = np.array(Image.open(root / "render.png"))
    assert pixels.shape == (96, 128, 3) and np.ptp(pixels) > 0
    cancel = root / "cancel"
    cancel.touch()
    cancelled = job("cancelled", cancel_file=str(cancel))
    assert invoke("cancel-job", "run", cancelled, 2)["jobs"][0]["status"] == "cancelled"
    existing = root / "existing.ply"
    existing.write_bytes(b"preserve")
    mixed = invoke("mixed", "batch", {"jobs": [None, job("zero", steps=0), cancelled,
                   job("sog", export_path="a.sog"), job("conflict", export_path=str(existing)),
                   job("recovery", steps=1)]}, 1)
    assert [j["status"] for j in mixed["jobs"]] == [
        "failed", "failed", "cancelled", "failed", "failed", "succeeded"]
    assert (mixed["failed"], mixed["cancelled"], mixed["succeeded"]) == (4, 1, 1)
    for entry in mixed["jobs"][:-1]:
        assert entry["reason"] and entry["export"] is None and entry["archive"] is None
    assert existing.read_bytes() == b"preserve"
    assert not (root / "cancelled").exists() and not any((root / "conflict").iterdir())
    check_ply(mixed["jobs"][-1])
    # Partial solver output with a failing exit must never be accepted.
    broken = root / "broken"
    broken.write_text('#!/bin/sh\necho partial > "$2"\necho diagnostic\nexit 23\n')
    broken.chmod(0o700)
    failed = invoke("failed", "run", job("partial"), 1, PENSIEVE_LOOPMAP_SOLVER=str(broken))
    assert "23" in failed["jobs"][0]["reason"] and not (root / "partial").exists()
    assert b"diagnostic" in (root / "failed.stderr").read_bytes()
    late = root / "late-cancel"
    slow = root / "slow"
    slow.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nimport time\n"
                    f"Path({str(late)!r}).touch()\ntime.sleep(90)\n")
    slow.chmod(0o700)
    interrupted = invoke("interrupt", "run", job("interrupt-out", cancel_file=str(late)),
                         2, PENSIEVE_LOOPMAP_SOLVER=str(slow))
    assert interrupted["jobs"][0]["stage"] == "solving"
    assert interrupted["jobs"][0]["elapsed_ms"] < 15000
    assert not (root / "interrupt-out").exists()
    print(f"PASS {profile} Studio / CLI, independent PLY, batch isolation, cancellation and no-clobber")


if __name__ == "__main__":
    if sys.argv[1] in ("debug", "release"):
        recheck(sys.argv[1], Path(sys.argv[2]))
    else:
        solve(*map(Path, sys.argv[1:]))
