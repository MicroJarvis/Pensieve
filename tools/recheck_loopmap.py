#!/usr/bin/env python3
"""#125 project-authored geometry only. No CLI paths or external solver."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

from check_deps import ROOT, require
from loopmap_npz import samples
from recheck_colmap import build
from test_recheck_loopmap import boundary_controls, controls, scene_controls, verify
from test_loopmap_research import cancellation_control, quality_controls

# Deliberately inserted out of order. Capture order is lexicographic, not numeric.
PHOTOS = {"图 3.png": ((48, 27), (30, 40, 255)),
          "2.png": ((64, 36), (80, 128, 99)),
          "10.png": ((80, 45), (255, 3, 0))}
# Independent, hand-measured grid correspondences. The second track starts
# on a different view. Last landmark sits at half the plane depth.
MATCHES = [[(0, 16, 8), (1, 16, 12), (2, 16, 9)],
           [(1, 20, 8), (2, 11, 7), (0, 20, 12)],
           [(0, 20, 4), (2, 11, 11), (1, 12, 8)],
           [(2, 6, 10), (0, 24, 8), (1, 16, 8)]]


def png(size, rgb):
    def chunk(key, payload):
        return (struct.pack(">I", len(payload)) + key + payload
                + struct.pack(">I", zlib.crc32(key + payload)))

    w, h = size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * w) * h)) + chunk(b"IEND", b""))


def fixture(label):
    """Analytic plane plus one foreground landmark, no adapter math."""
    unit = 2 if label == "rescaled" else 1
    images = np.empty((3, 3, 16, 32), dtype="<f4")
    for i, name in enumerate(sorted(PHOTOS)):
        images[i] = np.array(PHOTOS[name][1], dtype="<f4")[:, None, None] / 255
    k = np.array([[[16, 0, 16], [0, 16, 8], [0, 0, 1]]] * 2 +
                 [[[20, 0, 16], [0, 8, 8], [0, 0, 1]]], dtype="<f4")
    poses = np.array([np.eye(4),
                      [[0, -1, 0, unit], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                      [[-1, 0, 0, 0], [0, -1, 0, .5 * unit], [0, 0, 1, 0], [0, 0, 0, 1]]],
                     dtype="<f4")
    depth = np.full((3, 16, 32), 4 * unit, dtype="<f4")
    depth[0, 8, 24] = depth[1, 8, 16] = depth[2, 10, 6] = 2 * unit
    if label == "wrong-depth":
        depth[1, 12, 16] = 5
    if label == "shift":
        poses[1, 0, 3] += .25
    y, x = np.indices((16, 32)) - np.array([8, 16])[:, None, None]
    a, b, c = depth
    points = np.array([np.stack((x*a/16, y*a/16, a), -1),
                       np.stack((poses[1, 0, 3]-y*b/16, x*b/16, b), -1),
                       np.stack((-x*c/20, .5*unit-y*c/8, c), -1)], dtype="<f4")
    data = dict(frames=np.array(sorted(PHOTOS)), images=images, depth=depth, points=points,
                intrinsics=k, camera_to_world=poses, refinement_steps=8)
    matches = deepcopy(MATCHES)
    if label == "missing":
        del data["points"]
    elif label == "extra":
        data["fake"] = 0
    elif label == "wrong-type":
        data["images"] = images.astype("<i4")
    elif label == "wrong-shape":
        data["points"] = points.reshape((3, 32, 16, 3))
    elif label == "empty":
        data["depth"] = depth[:0]
    elif label == "order":
        data["frames"] = data["frames"][::-1]
    elif label == "duplicate":
        data["frames"][1] = "10.png"
    elif label == "renamed":
        data["frames"][1] = "../.png"
    elif label == "photos":
        images[0, 2, 0, 0] = 1
    elif label == "steps":
        data["refinement_steps"] = 7
    elif label == "nan":
        points[2, 15, 31, 1] = np.nan
    elif label == "infinity":
        depth[0, 1, 1] = np.inf
    elif label == "zero":
        depth[0, 1, 1] = 0
    elif label == "untracked":
        points[0, 1, 1, 1] += 1
    elif label == "skew":
        k[0, 0, 1] = 1
    elif label == "focal":
        k[2, 1, 1] = 0
    elif label == "reflection":
        poses[1, 0, 1] = 1
        points[1, :, :, 0] = 2 - points[1, :, :, 0]
    elif label == "last-row":
        poses[0, 3, 1] = 1
    elif label == "reference":
        poses[:, 2, 3] = 1
        points[:, :, :, 2] += 1
    elif label == "no-tracks":
        matches.clear()
    elif label == "single":
        matches[0] = matches[0][:1]
    elif label == "repeat":
        matches[0][1] = (0, 1, 1)
    elif label == "reused":
        matches.append(matches[0])
    elif label == "orphan":
        matches = [match[:2] for match in matches[:1]]
    elif label == "bounds":
        matches[0][1] = (1, 32, 15)
    elif label == "mismatch":
        matches[0][1] = (1, 15, 12)
    elif label == "zero-baseline":
        poses[1] = poses[0]
        points[1] = points[0]
        depth[1] = depth[0]
        matches = [[(0, 16, 8), (1, 16, 8)]]
    payload = BytesIO()
    np.savez_compressed(payload, **data)
    return payload.getvalue()[:-10] if label == "truncated" else payload.getvalue(), matches


def capture(out, probe, label):
    root = out / label
    (root / "images").mkdir(parents=True)
    mode = {"no-format": "external", "require-metric": "metric"}.get(label, "synthetic")
    request = b""
    if mode != "external":
        for name, photo in PHOTOS.items():
            (root / "images" / name).write_bytes(png(*photo))
        payload, matches = fixture(label)
        (root / "scene.npz").write_bytes(payload)
        (root / "matches.json").write_text(json.dumps(matches))
        try:
            request = json.dumps(samples(payload, PHOTOS, matches, 32), allow_nan=False).encode()
        except ValueError as error:
            return [label, "npz", None, "", str(error)]
        (root / "samples.json").write_bytes(request)
    run = subprocess.run([probe, mode, root], input=request, env={"PATH": str(out / "empty")},
                         cwd=root, timeout=10, capture_output=True)
    return [label, "rust", run.returncode, run.stdout.decode(), run.stderr.decode()]


def main():
    require(len(sys.argv) == 1, "only fresh synthetic controls")
    parent = ROOT / "target/125/controls"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="geometry-", dir=parent))
    print(out, flush=True)
    (out / "empty").mkdir()
    probe = build(out, "tools/loopmap_probe.rs", ("serde_json",),
                  flags=("--cfg", "loopmap_controls"))
    labels = ("original rescaled missing extra wrong-type wrong-shape empty truncated order duplicate "
              "renamed photos steps nan infinity zero untracked focal bounds skew reflection last-row reference "
              "no-tracks single repeat reused orphan mismatch shift wrong-depth zero-baseline "
              "require-metric no-format").split()
    records = [capture(out, probe, key) for key in labels]
    path = out / "records.json"
    path.write_text(json.dumps(records, ensure_ascii=False))
    verify(json.loads(path.read_text()))
    controls(records)
    scene_controls()
    boundary_controls(out, (out / "original/scene.npz").read_bytes(), probe)
    quality_controls(out, probe)
    cancellation_control(out)
    print(f"PASS #125 synthetic geometry only, NumPy {np.__version__}, 2 valid, {len(labels)-2} rejected,"
          " 12 boundary cases, interrupted publication and CLI cancellation", out)


if __name__ == "__main__":
    main()
