"""Independent #125 numeric oracle and capture mutation controls."""
import json
import math

from check_deps import require
from recheck_colmap import strict_object

NPZ_ERRORS = {
    "missing": "members", "extra": "members", "wrong-type": "images schema",
    "wrong-shape": "points schema", "empty": "depth length", "truncated": "invalid archive",
    "order": "frame order", "duplicate": "frame order", "renamed": "frame order",
    "photos": "image binding", "steps": "refinement steps", "nan": "points finite", "infinity": "depth finite",
    "zero": "nonpositive depth", "untracked": "dense geometry", "focal": "focal length",
    "bounds": "observation bounds",
}
RUST_ERRORS = {
    "skew": "invalid intrinsics", "reflection": "invalid camera_to_world",
    "last-row": "invalid camera_to_world", "reference": "invalid camera_to_world",
    "no-tracks": "empty geometry", "single": "missing cross-view observation",
    "repeat": "invalid correspondence", "reused": "invalid correspondence",
    "orphan": "unobserved view", "mismatch": "cross-view reprojection",
    "shift": "cross-view reprojection", "wrong-depth": "inconsistent world point",
    "zero-baseline": "zero baseline", "require-metric": "scale: Scale(Unknown)",
    "no-format": "NoFormatGrant",
}


def expected(unit):
    def image(i, name, w, h, xy):
        return dict(id=i, original=dict(path="images/" + name, width=w, height=h), mask=None, keypoints=xy)

    def camera(i, w, h, params):
        return dict(id=i, calibration=dict(width=w, height=h, model="PINHOLE", parameters=params))

    def frame(i, q, t):
        return dict(image_id=i, camera_id=i, world_to_camera=dict(rotation_wxyz=q, translation=t))

    def point(i, xyz, rgb, order):
        return dict(id=i, xyz=[unit*x for x in xyz], rgb=rgb, error_px=0.,
                    observations=[dict(image_id=j, keypoint_index=i-1) for j in order])

    s = math.sqrt(.5)
    return dict(version=1, source="LoopMap", source_version="synthetic-125/loopmap-infer-1.0.0/steps-8",
                world_frame="RightHandedXRightYDownZForward", scale="Unknown",
                cameras=[camera(1, 80, 45, [40., 45., 41.25, 23.90625]),
                         camera(2, 64, 36, [32., 36., 33., 19.125]),
                         camera(3, 48, 27, [30., 13.5, 24.75, 14.34375])],
                frames=[frame(1, [1., 0., 0., 0.], [0., 0., 0.]),
                        frame(2, [s, 0., 0., -s], [0., unit, 0.]),
                        frame(3, [0., 0., 0., 1.], [0., .5*unit, 0.])],
                images=[image(1, "10.png", 80, 45, [[41.25, 23.90625], [51.25, 35.15625],
                                                    [51.25, 12.65625], [61.25, 23.90625]]),
                        image(2, "2.png", 64, 36, [[33., 28.125], [41., 19.125],
                                                   [25., 19.125], [33., 19.125]]),
                        image(3, "图 3.png", 48, 27, [[24.75, 16.03125], [17.25, 12.65625],
                                                     [17.25, 19.40625], [9.75, 17.71875]])],
                points=[point(1, [0., 0., 4.], [255, 3, 0], [1, 2, 3]),
                        point(2, [1., 1., 4.], [80, 128, 99], [2, 3, 1]),
                        point(3, [1., -1., 4.], [255, 3, 0], [1, 3, 2]),
                        point(4, [1., 0., 2.], [30, 40, 255], [3, 1, 2])])


def compare(value, want, path="manifest"):
    require(type(value) is type(want), f"{path}: wrong type")
    if isinstance(want, dict):
        require(value.keys() == want.keys(), f"{path}: fields")
        for k in want:
            compare(value[k], want[k], f"{path}.{k}")
    elif isinstance(want, list):
        require(len(value) == len(want), f"{path}: size")
        for i, item in enumerate(want):
            compare(value[i], item, f"{path}[{i}]")
    elif isinstance(want, float):
        require(abs(value - want) < 1e-11, f"{path}: {value} != {want}")
    else:
        require(value == want, f"{path}: {value} != {want}")


def verify(records):
    labels = ["original", "rescaled", *NPZ_ERRORS, *RUST_ERRORS]
    require(len(records) == len(labels), "missing/extra result")
    for label, row in zip(labels, records, strict=True):
        name, stage, code, out, err = row
        require(name == label and isinstance(out, str) and isinstance(err, str), "case mismatch")
        if name in NPZ_ERRORS:
            require(row[1:] == ["npz", None, "", NPZ_ERRORS[name]], f"bad rejection {row}")
        elif name in RUST_ERRORS:
            require(type(code) is int and row[1:] == ["rust", 2, "", RUST_ERRORS[name] + "\n"],
                    f"bad rejection {row}")
        else:
            require(stage == "rust" and type(code) is int and code == 0 and not err, f"bad success {row}")
            compare(json.loads(out, object_pairs_hook=strict_object), expected(1. if name == "original" else 2.))


def controls(records):
    def reject(rows):
        try:
            verify(rows)
        except ValueError:
            return
        raise ValueError("forged capture accepted")

    reject(records[:-1])
    reject(records + [records[-1]])
    reject(records[::-1])
    reject(records[:2] + [records[3]] + records[3:])
    for i, j, value in [(0, 2, False), (0, 3, "PASS"), (0, 3, records[0][3][:-1]),
                        (0, 3, '{"version":1,' + records[0][3][1:]), (0, 4, "warning"),
                        (2, 1, "rust"), (-1, 2, 0), (-1, 3, records[0][3]), (-1, 4, "invalid\n")]:
        rows = [row.copy() for row in records]
        rows[i][j] = value
        reject(rows)
    for path, value in [
        (("source",), "COLMAP"), (("source_version",), "real"), (("version",), True),
        (("scale",), {"MetersPerUnit": 1}), (("frames", 1, "world_to_camera", "translation", 1), -1.),
        (("frames", 1, "world_to_camera", "rotation_wxyz", 3), math.sqrt(.5)),
        (("cameras", 0, "calibration", "parameters", 2), 40.),
        (("images", 0, "original", "path"), "images/2.png"), (("images", 1, "keypoints", 0, 1), 28.),
        (("points",), []), (("points", 1, "xyz", 1), -1.), (("points", 0, "error_px"), .01),
        (("points", 1, "observations", 0, "keypoint_index"), 0),
        (("points", 0, "observations"), [dict(image_id=1, keypoint_index=0)]),
    ]:
        rows = [row.copy() for row in records]
        data = obj = json.loads(rows[0][3])
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value
        rows[0][3] = json.dumps(data)
        reject(rows)


def boundary_controls(root, payload, probe):
    """No local authorization or installation needed for negative controls."""
    from hashlib import sha256
    import struct
    import subprocess
    from io import BytesIO
    from zipfile import ZIP_DEFLATED, ZipFile

    from loopmap_research import bound, guard
    from loopmap_npz import samples
    from recheck_loopmap import PHOTOS, MATCHES

    def denied(reason, action, *args):
        try:
            action(*args)
        except ValueError as error:
            require(str(error) == reason, f"unexpected failure: {error}")
        else:
            raise ValueError(f"missing rejection: {reason}")

    for key in guard.PINS:
        denied("installation fingerprint", guard.fingerprints, guard.PINS | {key: "0"*64})
    guard.fingerprints(guard.PINS)
    work = root / "gone"
    job = root / ("job-" + "1"*32)
    info = dict(job=job.name, pins=guard.PINS, frames=guard.FRAMES, matches=guard.MATCHES,
                argv=guard.command(job, work), env=guard.environment(work))

    def frame(record, body=payload):
        header = json.dumps(record).encode()
        return (f"{len(header)} {sha256(header).hexdigest()} {sha256(body).hexdigest()} "
                f"{sha256(header + body).hexdigest()}\n".encode() + header + body)

    raw = frame(info)
    require(bound(raw, job)[1] == payload, "bound control")
    denied("job mismatch", bound, raw, root / ("job-" + "2"*32))
    # Graft a different job's payload together with its matching output digest.
    foreign = frame(info | {"job": "job-" + "3"*32}, payload + b"other")
    graft = raw.replace(raw.split()[2], foreign.split()[2], 1) + b"other"
    denied("digest mismatch", bound, graft, job)
    denied("digest mismatch", bound, raw[:-1] + b"\x01", job)
    denied("digest mismatch", bound, raw.replace(b"job-", b"bad-", 1), job)
    for key, value in (("pins", guard.PINS | {"checkpoint": "x"}), ("frames", "x"), ("matches", "x")):
        denied("job mismatch", bound, frame(info | {key: value}), job)
    for key, value in (("argv", info["argv"][:-1]), ("env", info["env"] | {"HF_HUB_OFFLINE": "0"})):
        denied("launch mismatch or cleanup failed", bound, frame(info | {key: value}), job)
    oversized = bytearray(payload)
    central = oversized.index(b"PK\x01\x02")
    struct.pack_into("<I", oversized, central + 24, 21*1024**2)
    invalid = BytesIO()
    with ZipFile(BytesIO(payload)) as src, ZipFile(invalid, "w", compression=ZIP_DEFLATED) as dst:
        for name in src.namelist():
            member = src.read(name)
            if name == "depth.npy":
                member = member.replace(b"'<f4'", b"'|O8'", 1)
            dst.writestr(name, member)
    denied("depth schema", samples, invalid.getvalue(), PHOTOS, MATCHES, 32)
    for data, error in [(bytes(20*1024**2+1), "archive limit"), (payload+b"x", "invalid archive"),
                        (oversized, "expanded limit")]:
        denied(error, samples, data, PHOTOS, MATCHES, 32)
    result = subprocess.run([probe, "personal", root], input=bytes(32), capture_output=True, timeout=5)
    require((result.returncode, result.stdout, result.stderr) == (2, b"", b"format\n"), "unbound Rust format")
    print("checked fingerprint, job, model, input, output, protocol, NPZ limits and unbound format controls")


def scene_controls():
    """Independent analytic depth, projection, occlusion and evidence tests."""
    import hashlib
    import numpy as np
    from copy import deepcopy
    from loopmap_research import guard
    from loopmap_stills import correspondences, png, render
    from loopmap_truth import audit, truth

    frames, layers = zip(*(render(i) for i in range(5)))
    plan = [[f"{i:03d}.png", 384, 256, hashlib.sha256(png(rgb)).hexdigest()]
            for i, rgb in enumerate(frames)]
    matches = correspondences(frames, layers)
    for obj, pin in ((matches, guard.MATCHES), (plan, guard.FRAMES)):
        require(hashlib.sha256(json.dumps(obj).encode()).hexdigest() == pin, "fixed plan changed")
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[:, 0, 3] = np.arange(5)
    k = np.tile([[300., 0., 192.], [0., 300., 128.], [0., 0., 1.]], (5, 1, 1))
    depth = 300 / np.array(layers)
    y, x = np.indices((256, 384))
    points = np.stack(((x-192)*depth/300 + np.arange(5)[:, None, None],
                       (y-128)*depth/300, depth), axis=-1)
    data = dict(camera_to_world=poses, intrinsics=k, depth=depth, points=points)
    report = [[i, j, [u, v], [u, v], 0., 0.] for i, track in enumerate(matches)
              for j, u, v in track[1:]]
    require(not audit(matches, data, report)["violations"], "truth rejection")

    def reject(reason, function, *args):
        try:
            function(*args)
        except ValueError as error:
            require(str(error) == reason, "unexpected truth failure")
            return
        raise ValueError("forged measurement accepted")

    bad = deepcopy(matches)
    # A middle-plane landmark moves behind the front plane.
    bad[0] = [(j, 200-15*j, 161) for j in range(5)]
    reject("truth occlusion", truth, bad)
    reject("audit count", audit, matches, data, report[1:])
    reject("audit index", audit, matches, data, report[::-1])
    for field, value, reason in [(3, [-1, -1], "independent disagreement"),
                                 (4, 13., "audit verdict"), (5, .26, "audit verdict")]:
        changed = deepcopy(report)
        changed[0][field] = value
        reject(reason, audit, matches, data, changed)
    _, u, v = matches[0][0]
    depth[0, v, u] *= 2
    reject("depth lookup", audit, matches, data, report)
    print("checked fixed plan, 580 visible samples, 464 held-out projections, scale, occlusion and tampering")
