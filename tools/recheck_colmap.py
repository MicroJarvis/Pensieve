#!/usr/bin/env python3
"""#122 local synthetic, solver-free replay. Python 3.11+, no third-party modules."""
import json
from pathlib import Path
import secrets
import struct
import subprocess
import sys
import tempfile
import zlib

from check_deps import ROOT, require

CAM = "sparse/0/cameras.bin"
IMG = "sparse/0/images.bin"
PTS = "sparse/0/points3D.bin"
PHOTO = "images/sub/a.png"
MASK = "masks/sub/a.png.png"
UNMATCHED = 2**64 - 1


def png(w, h, rgb=False):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", w, h, 8, 2 if rgb else 0, 0, 0, 0)
    rows = b"".join(b"\0" + bytes([y + 1]) * (w * (3 if rgb else 1)) for y in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def fixture(big):
    # Wire data only. No serialization from the expected manifest.
    cameras = (pack("Q", 3)
               + pack("IiQQ8d", 20, 4, 12, 8, 10.125, 9.25, 6, 4, -0.125, 0.01765432101234568, .001, -.002)
               + pack("IiQQ3d", 2, 0, 8, 8, 7, 4, 4)
               + pack("IiQQ4d", 10, 1, 8, 6, 5, 4, 4, 3))
    images = (pack("Q", 4)
              + pack("I7dI", 42, 1, 0, 0, 0, 0, 0, 0, 10) + b"sub/a.png\0"
              + pack("QddQddQ", 2, 4, 3, 1234, 4.625, 3.5, big)
              + pack("I7dI", 7, 1, 0, 0, 1, 0, -0., .25, 20) + b"b.png\0"
              + pack("QddQddQ", 2, 1, 2, UNMATCHED, 6, 4, 1234)
              + pack("I7dI", 99, 1, 0, 0, 0, 1, 0, 0, 10) + b"c.png\0"
              + pack("QddQddQ", 2, 5, 3, 1234, 5.625, 3.5, big)
              + pack("I7dI", 33, .5, .5, -.5, .5, -1, 2, 3, 2) + "图 4.png\0".encode()
              + pack("Q", 0))
    points = (pack("Q", 2)
              + pack("Q3d3BdQ6I", 1234, 0, 0, 5, 255, 0, 128, 0, 3, 42, 0, 7, 1, 99, 0)
              + pack("Q3d3BdQ4I", big, .625, .625, 5, 8, 16, 32, .12345678901234568, 2, 99, 1, 42, 1))
    files = {CAM: cameras, IMG: images, PTS: points}
    for name, w, h in [("sub/a.png", 8, 6), ("b.png", 12, 8), ("c.png", 8, 6), ("图 4.png", 8, 8)]:
        files["images/" + name] = png(w, h, True)
        files["masks/" + name + ".png"] = png(w, h)
    return files


def expected(big, mode):
    def image(i, name, w, h, xy):
        return dict(id=i, original=dict(path="images/" + name, width=w, height=h),
                    mask=None if mode == "metric" else dict(path="masks/" + name + ".png", width=w, height=h),
                    keypoints=xy)

    def frame(i, c, q, t):
        return dict(image_id=i, camera_id=c, world_to_camera=dict(rotation_wxyz=q, translation=t))

    def camera(i, w, h, model, params):
        return dict(id=i, calibration=dict(width=w, height=h, model=model, parameters=params))

    def obs(i, k):
        return dict(image_id=i, keypoint_index=k)

    return dict(
        version=1, source="COLMAP", source_version="synthetic-122",
        world_frame="RightHandedXRightYDownZForward",
        scale={"MetersPerUnit": 0.125} if mode == "metric" else "Unknown",
        cameras=[camera(20, 12, 8, "OPENCV", [10.125, 9.25, 6., 4., -.125, .01765432101234568, .001, -.002]),
                 camera(2, 8, 8, "SIMPLE_PINHOLE", [7., 4., 4.]),
                 camera(10, 8, 6, "PINHOLE", [5., 4., 4., 3.])],
        images=[image(42, "sub/a.png", 8, 6, [[4., 3.], [4.625, 3.5]]),
                image(7, "b.png", 12, 8, [[1., 2.], [6., 4.]]),
                image(99, "c.png", 8, 6, [[5., 3.], [5.625, 3.5]]),
                image(33, "图 4.png", 8, 8, [])],
        frames=[frame(42, 10, [1., 0., 0., 0.], [0., 0., 0.]),
                frame(7, 20, [1., 0., 0., 1.], [0., -0., .25]),
                frame(99, 10, [1., 0., 0., 0.], [1., 0., 0.]),
                frame(33, 2, [.5, .5, -.5, .5], [-1., 2., 3.])],
        points=[dict(id=1234, xyz=[0., 0., 5.], rgb=[255, 0, 128], error_px=0.,
                     observations=[obs(42, 0), obs(7, 1), obs(99, 0)]),
                dict(id=big, xyz=[.625, .625, 5.], rgb=[8, 16, 32], error_px=.12345678901234568,
                     observations=[obs(99, 1), obs(42, 1)])])


def patch(data, offset, fmt, *values):
    copy = bytearray(data)
    struct.pack_into("<" + fmt, copy, offset, *values)
    return bytes(copy)


def cases(big):
    files = fixture(big)
    yield "masked", "masked", {}, expected(big, "masked")
    yield "metric", "metric", {k: None for k in files if k.startswith("masks/")}, expected(big, "metric")
    yield "unknown-scale", "require", {}, "scale: Scale(Unknown)"
    for key in (CAM, IMG, PTS):
        name = Path(key).name
        raw = files[key]
        for suffix, replacement, error in [
            ("missing", None, "0: Read(NotFound)"),
            ("short", raw[:7], "0: Truncated"),
            ("overflow", patch(raw, 0, "Q", UNMATCHED), "8: Truncated"),
            ("extra", raw + b"x", f"{len(raw)}: TrailingBytes"),
        ]:
            yield name + "-" + suffix, "masked", {key: replacement}, name + "@" + error

    for path, field in [(PHOTO, "original"), (MASK, "mask")]:
        for suffix, replacement, error in [
            ("missing", None, f"images[0].{field}.path: MissingFile"),
            ("wrong-size", png(7, 6), f"images[0].{field}.width: FileSizeMismatch"),
            ("bad", b"bad", f"images[0].{field}.path: InvalidRaster"),
            ("short", files[path][:-1], f"{path}: TruncatedRaster"),
        ]:
            yield field + "-" + suffix, "masked", {path: replacement}, error
    yield "rgb-mask", "masked", {MASK: files[PHOTO]}, MASK + ": MaskFormat"

    image = files[IMG]
    name = image.index(b"sub/a.png")
    k = name + 10  # first keypoint count
    second = k + 8 + 48
    point = files[PTS]
    track = 8 + 51
    p2 = track + 24
    for label, path, offset, fmt, value, error in [
        ("camera-id", CAM, 96, "I", 20, "cameras[1].id: DuplicateId"),
        ("image-id", IMG, second, "I", 42, "images[1].id: DuplicateId"),
        ("point-id", PTS, p2, "Q", 1234, "points[1].id: DuplicateId"),
        ("reserved", PTS, 8, "Q", UNMATCHED, "points3D.bin@16: ReservedId"),
        ("model", CAM, 12, "i", 2, "cameras.bin@16: UnsupportedModel(2)"),
        ("width", CAM, 16, "Q", 2**32 + 12, "cameras.bin@24: DimensionOverflow"),
        ("focal", CAM, 32, "d", 0., "cameras[0].calibration: Camera(FocalLength)"),
        ("rotation", IMG, 12, "d", 0., "frames[0].world_to_camera: Camera(Rotation)"),
        ("translation", IMG, 44, "d", float("nan"), "frames[0].world_to_camera: Camera(Translation)"),
        ("missing-camera", IMG, 68, "I", 44, "frames[0].camera_id: MissingCamera(CameraId(44))"),
        ("escape", IMG, name, "9s", b"../aa.png", f"images.bin@{k}: InvalidName"),
        ("bad-utf8", IMG, name, "B", 255, f"images.bin@{k}: InvalidName"),
        ("keypoint-count", IMG, k, "Q", UNMATCHED, f"images.bin@{k+8}: Truncated"),
        ("outside", IMG, k+8, "d", 8., "images[0].keypoints[0]: InvalidKeypoint"),
        ("orphan", IMG, k+24, "Q", 500, "images[0].keypoints[0].point_id: PointLinkMismatch"),
        ("contradiction", IMG, k+24, "Q", big, "images[0].keypoints[0].point_id: PointLinkMismatch"),
        ("only-track", IMG, k+24, "Q", UNMATCHED, "images[0].keypoints[0].point_id: PointLinkMismatch"),
        ("only-image", IMG, second+64+6+24, "Q", big, "images[1].keypoints[0].point_id: PointLinkMismatch"),
        ("xyz", PTS, 16, "d", float("inf"), "points[0].xyz: InvalidPosition"),
        ("error", PTS, 43, "d", -.1, "points[0].error_px: InvalidError"),
        ("track-count", PTS, 51, "Q", UNMATCHED, "points3D.bin@59: Truncated"),
        ("missing-image", PTS, track, "I", 91, "points[0].observations[0].image_id: MissingImage(ImageId(91))"),
        ("bad-index", PTS, track+4, "I", 2, "points[0].observations[0].keypoint_index: KeypointOutOfBounds"),
        ("repeat-view", PTS, track+8, "I", 42, "points[0].observations[1]: DuplicateObservation"),
        ("shared-keypoint", PTS, p2+55, "I", 0, "points[1].observations[0]: DuplicateObservation"),
    ]:
        yield label, "masked", {path: patch(files[path], offset, fmt, value)}, error
    yield "empty-track", "masked", {PTS: patch(point[:p2+51], p2+43, "Q", 0)}, "points[1].observations: EmptyTrack"
    yield "no-images", "masked", {IMG: pack("Q", 0)}, "images: NoImages"
    yield "no-points", "masked", {PTS: pack("Q", 0)}, "images[0].keypoints[0].point_id: PointLinkMismatch"
    dup = image.replace(b"c.png\0", b"b.png\0")
    yield "duplicate-name", "masked", {IMG: dup}, f"images.bin@{image.index(b'c.png')+6}: DuplicateName"
    yield "camera-tail", "masked", {CAM: files[CAM][:-1]}, "cameras.bin@192: Truncated"
    yield "image-tail", "masked", {IMG: image[:-1]}, f"images.bin@{len(image)-8}: Truncated"
    yield "track-tail", "masked", {PTS: point[:-1]}, f"points3D.bin@{p2+51}: Truncated"


def strict_object(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON field")
    return dict(pairs)


def verify(records, big):
    plan = list(cases(big))
    require(len(plan) == len(records) == 56, "missing or extra case")
    require(len(set(row[0] for row in plan)) == len(plan), "duplicate case")
    for record, (name, _, _, want) in zip(records, plan, strict=True):
        label, code, out, err = record
        require(label == name, f"expected {name}, got {label}")
        require(type(code) is int and isinstance(out, str) and isinstance(err, str), "invalid capture")
        if isinstance(want, str):
            require((code, out, err) == (2, "", want + "\n"), f"{name}: expected {want}, got {record}")
        else:
            require(code == 0 and not err, f"{name}: exit {code}, stderr {err}")
            actual = json.loads(out, object_pairs_hook=strict_object)
            # Preserve signed zeros, array order, integer/float and boolean distinctions.
            require(json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(want, sort_keys=True),
                    f"{name}: manifest mismatch")
            links = {image["id"]: [None] * len(image["keypoints"]) for image in actual["images"]}
            for point in actual["points"]:
                for obs in point["observations"]:
                    row = links[obs["image_id"]]
                    index = obs["keypoint_index"]
                    require(row[index] is None, "shared keypoint")
                    row[index] = point["id"]
            require(links == {42: [1234, big], 7: [None, 1234], 99: [1234, big], 33: []},
                    "wrong reverse links")


def build(out, source="tools/colmap_probe.rs", extra=(), *, flags=()):
    log = subprocess.check_output(["cargo", "build", "--offline", "--locked", "-p", "pensieve-io",
                                   "--message-format=json"], cwd=ROOT)
    (out / "build.jsonl").write_bytes(log)
    rows = list(map(json.loads, log.splitlines()))
    probe = out / "probe"
    args = ["rustc", "--edition=2024", "-Dwarnings", *flags, source, "-o", probe]
    for directory in sorted({Path(f).parent for row in rows for f in row.get("filenames", [])}):
        require(directory.resolve(strict=True).is_relative_to(ROOT / "target/debug"), "unexpected library")
        args.extend(["-L", f"dependency={directory}"])
    for name in ("pensieve_io", "pensieve_reconstruction", *extra):
        lib, = [Path(f) for row in rows if row.get("target", {}).get("name") == name
                for f in row["filenames"] if f.endswith(".rlib")]
        require(lib.resolve(strict=True).is_relative_to(ROOT / "target/debug"), "unexpected library")
        args.extend(["--extern", f"{name}={lib}"])
    subprocess.run(args, check=True, cwd=ROOT)
    return probe


def main():
    require(len(sys.argv) == 1, "fresh captures only")
    parent = ROOT / "target/122"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=parent, prefix="colmap-"))
    print(out, flush=True)
    probe = build(out)
    big = 2**63 + secrets.randbelow(2**63 - 1)
    files = fixture(big)
    (out / "point-id.txt").write_text(str(big))
    empty = out / "empty"
    empty.mkdir()
    records = []
    for name, mode, edits, want in cases(big):
        root = out / name
        for key, data in (files | edits).items():
            path = root / key
            if data is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        run = subprocess.run([probe, root, mode, "synthetic-122"], cwd=root, env={"PATH": str(empty)},
                             capture_output=True, timeout=10)
        records.append((name, run.returncode, run.stdout.decode(), run.stderr.decode()))
        if isinstance(want, dict):
            (out / f"{name}.expected.json").write_text(json.dumps(want, ensure_ascii=False))
    capture = out / "records.json"
    capture.write_text(json.dumps(records, ensure_ascii=False))
    verify(records, big)
    require(capture.read_bytes() == json.dumps(records, ensure_ascii=False).encode(), "capture drift")
    for name, code, out_text, err in records:
        print(name, code, err.strip() or out_text)
    from test_recheck_colmap import controls
    controls(records, big, verify)
    print("PASS #122 masked and metric imports, 54 rejected inputs, empty PATH", out)


if __name__ == "__main__":
    main()
