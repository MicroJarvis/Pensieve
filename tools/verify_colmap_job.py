"""Independent #123 artifact checks, called only after a successful admitted run."""
from contextlib import closing
import json
import math
import sqlite3
import struct

from check_deps import require
from colmap_views import NAMES
from recheck_colmap import pack, UNMATCHED


def residual(pose, point, pixel):
    # Explicit Hamilton rotation matrix independent of the Rust glam implementation.
    q = pose["rotation_wxyz"]
    w, x, y, z = (v / math.hypot(*q) for v in q)
    rows = ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
    a, b, c = (sum(u*v for u, v in zip(row, point, strict=True)) + t
               for row, t in zip(rows, pose["translation"], strict=True))
    require(c > 0 and all(map(math.isfinite, (a, b, c))), "invalid depth")
    return math.hypot(720*a/c+400-pixel[0], 720*b/c+300-pixel[1])


def database(path, names, camera, keys):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity")
        require(db.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id").fetchall()
                == sorted((i, name, camera) for i, name in names.items()), "SQLite image mapping")
        require(db.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchall()
                == [(camera, 1, 800, 600, pack("4d", 720, 720, 400, 300))], "SQLite calibration")
        seen = set()
        for i, n, cols, data in db.execute("SELECT image_id, rows, cols, data FROM keypoints"):
            require(i not in seen and n == len(keys[i]) and n > 0 and cols in (2, 4, 6)
                    and len(data) == n*cols*4, "keypoint dimensions")
            seen.add(i)
            require(all(tuple(pixel) == struct.unpack_from("<ff", data, j*cols*4)
                        for j, pixel in enumerate(keys[i])), "keypoint coordinates")
        require(seen == names.keys(), "missing keypoints")
        desc = db.execute("SELECT image_id, rows, cols, length(data) FROM descriptors").fetchall()
        require(sorted(desc) == sorted((i, len(k), 128, 128*len(k)) for i, k in keys.items()),
                "descriptor inventory")
        for table in ("matches", "two_view_geometries"):
            connected = set()
            for pair, n, cols, data in db.execute(f"SELECT pair_id, rows, cols, data FROM {table}"):
                a, b = divmod(pair, 2**31-1)
                require(a in keys and b in keys and a < b, "unknown image pair")
                if not n:
                    continue
                require(n > 0 and cols == 2 and len(data) == n*8, "match dimensions")
                require(all(u < len(keys[a]) and v < len(keys[b])
                            for u, v in struct.iter_unpack("<II", data)), "match indices")
                connected.update((a, b))
            require(connected == names.keys(), f"incomplete {table}")


def artifacts(data, blobs, metrics):
    """Re-encode every table including *both* directions of the point graph."""
    require((data["version"], data["source"], data["source_version"], data["scale"], data["world_frame"])
            == (1, "COLMAP", "4.2.0", "Unknown", "RightHandedXRightYDownZForward"), "source contract")
    camera, = data["cameras"]
    cid = camera["id"]
    require(camera["calibration"] == dict(model="PINHOLE", width=800, height=600,
                                           parameters=[720, 720, 400, 300]), "camera")
    require(blobs["cameras.bin"] == pack("QIiQQ4d", 1, cid, 1, 800, 600, 720, 720, 400, 300),
            "camera bytes")
    names, poses, keys = {}, {}, {}
    for image, frame in zip(data["images"], data["frames"], strict=True):
        i = image["id"]
        name = image["original"]["path"].removeprefix("images/")
        require(image["original"] == dict(path="images/"+name, width=800, height=600)
                and image["mask"] is None and frame["image_id"] == i and frame["camera_id"] == cid
                and i not in names, "frame mapping")
        names[i], poses[i], keys[i] = name, frame["world_to_camera"], image["keypoints"]
    require(sorted(names.values()) == list(NAMES), "registration")
    points = data["points"]
    require(len(points) >= 100, "insufficient reconstruction")
    raw = bytearray(pack("Q", len(points)))
    links, observed, ids, errors = {}, set(), set(), []
    for point in points:
        pid, track = point["id"], point["observations"]
        require(pid not in ids and pid != UNMATCHED and len(track) >= 2, "invalid point")
        ids.add(pid)
        raw += pack("Q3d3BdQ", pid, *point["xyz"], *point["rgb"], point["error_px"], len(track))
        current, visited = [], set()
        for obs in track:
            i, k = obs["image_id"], obs["keypoint_index"]
            require(i not in visited and (i, k) not in links and 0 <= k < len(keys[i]), "bad track")
            visited.add(i)
            observed.add(i)
            links[i, k] = pid
            current.append(residual(poses[i], point["xyz"], keys[i][k]))
            raw += pack("II", i, k)
        require(abs(math.fsum(current)/len(current) - point["error_px"]) <= 1e-6, "reported error")
        errors.extend(current)
    require(raw == blobs["points3D.bin"] and observed == names.keys(), "points/observations")
    raw = bytearray(pack("Q", len(names)))
    for i, name in names.items():
        pose = poses[i]
        raw += pack("I7dI", i, *pose["rotation_wxyz"], *pose["translation"], cid)
        raw += name.encode() + b"\0" + pack("Q", len(keys[i]))
        for k, xy in enumerate(keys[i]):
            raw += pack("ddQ", *xy, links.get((i, k), UNMATCHED))
    require(raw == blobs["images.bin"], "images/links")
    count = len(errors)
    rms = math.sqrt(math.fsum(e*e for e in errors)/count)
    want = (math.fsum(errors)/count, rms, max(errors))
    require(rms <= 1 and max(errors) <= 4, "residual threshold")
    fields = metrics.split()
    require(fields[:3] == list(map(str, (len(names), len(points), count))) and len(fields) == 6
            and all(abs(float(a)-b) < 1e-8 for a, b in zip(fields[3:], want, strict=True)), "metrics")
    return names, cid, keys


def read(root):
    folder = root / "artifacts"
    blobs = {name: (folder / name).read_bytes() for name in ("cameras.bin", "images.bin", "points3D.bin")}
    return blobs, (folder / "metrics.txt").read_text()


def verify_live(root, data):
    events = (root / "artifacts/events.log").read_text().splitlines()
    actions = [line for line in events if not line.startswith("Log { ")]
    require(actions == ['Resolved("/opt/homebrew/Cellar/colmap/4.2.0_2/bin/colmap")',
                        'Version("COLMAP 4.2.0 (Commit Unknown on Unknown without GPU support)")',
                        "Progress(30)", "Progress(60)", "Progress(90)", "Progress(100)"],
            "process events")
    require(any(line.startswith("Log { stage: Version, stream: Stdout, ") for line in events),
            "missing version probe")
    names, camera, keys = artifacts(data, *read(root))
    database(root / "artifacts/database.db", names, camera, keys)
    print(json.dumps(names, sort_keys=True))


def mutations(root, data):
    blobs, metrics = read(root)
    cases = [(data, blobs, metrics+" 0"), (data, blobs, "8 0 0 0 0 0"),
             (data | {"points": []}, blobs, metrics), (data | {"source_version": "4.2.01"}, blobs, metrics),
             (data | {"images": data["images"][:-1]}, blobs, metrics)]
    for name, raw in blobs.items():
        for fake in (raw[:-1], raw + b"x", bytes([raw[0] ^ 1]) + raw[1:]):
            cases.append((data, blobs | {name: fake}, metrics))
    for model, files, summary in cases:
        try:
            artifacts(model, files, summary)
        except ValueError:
            continue
        raise ValueError("accepted corrupted live evidence")
    print(f"Rejected {len(cases)} corrupt artifact sets")
