"""#125 bounded, in-memory parser. Caller proves provenance first.
No model, checkpoint, arbitrary archive path, process discovery or execution.
"""
from io import BytesIO
from math import isclose, prod
import struct
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np

from check_deps import require


def arrays(payload, schema):
    """Accept exactly the seven compressed, little-endian, non-object NPY members."""
    require(len(payload) <= 20 * 1024**2, "archive limit")
    require(len(payload) >= 22 and payload[:4] == b"PK\x03\x04"
            and payload[-22:-18] == b"PK\x05\x06" and payload[-2:] == bytes(2), "invalid archive")
    disk, start, count, total, length, offset = struct.unpack("<4HII", payload[-18:-2])
    require(disk == start == 0 and count == total == 7, "members")
    require(length <= 4096 and length + offset == len(payload)-22, "directory")
    try:
        with ZipFile(BytesIO(payload)) as archive:
            require(sorted(info.orig_filename for info in archive.infolist())
                    == sorted(k + ".npy" for k in schema), "members")
            require(sum(info.file_size for info in archive.infolist()) <= 20 * 1024**2, "expanded limit")
            result = {}
            for key, (shape, dtype) in schema.items():
                info = archive.getinfo(key + ".npy")
                size = prod(shape) * np.dtype(dtype).itemsize
                require(info.compress_type == ZIP_DEFLATED and not info.flag_bits & 1
                        and size < info.file_size <= size + 4096, key + " length")
                body = BytesIO(archive.read(info))
                require(np.lib.format.read_magic(body) == (1, 0), key + " version")
                dimensions, fortran, actual = np.lib.format.read_array_header_1_0(body)
                require(actual == np.dtype(dtype) and dimensions == shape and not fortran
                        and body.tell() + size == info.file_size, key + " schema")
                values = np.frombuffer(body.read(), dtype=dtype).reshape(shape)
                if key != "frames":
                    require(np.isfinite(values).all(), key + " finite")
                result[key] = values
            return result
    except (BadZipFile, EOFError) as error:
        raise ValueError("invalid archive") from error


def samples(payload, photos, matches, long_side):
    return decode(payload, photos, matches, long_side)[0]


def decode(payload, photos, matches, long_side):
    """Bind the inference grid and ordered frames to the independent photo plan.
    Photos are orientation-1 RGB, solid controls or exact-size research frames.
    Matches are observed integer grid indices, never synthesized from the poses.
    """
    names = sorted(photos)
    n = len(names)
    require(2 <= n <= 5 and 0 < long_side <= 384 and long_side % 16 == 0, "input plan")
    source, _ = photos[names[0]]
    scale = long_side / max(source)
    w, h = (max(1, int(side * scale / 16 + .5)) * 16 for side in source)
    data = arrays(payload, {
        "frames": ((n,), f"<U{max(map(len, names))}"),
        "images": ((n, 3, h, w), "<f4"),
        "intrinsics": ((n, 3, 3), "<f4"),
        "camera_to_world": ((n, 4, 4), "<f4"),
        "depth": ((n, h, w), "<f4"),
        "points": ((n, h, w, 3), "<f4"),
        "refinement_steps": ((), "<i8"),
    })
    require(data["frames"].tolist() == names, "frame order")
    require(int(data["refinement_steps"]) == 8, "refinement steps")
    require((data["depth"] > 0).all(), "nonpositive depth")
    views = []
    v, u = np.indices((h, w))
    for i, name in enumerate(names):
        size, color = photos[name]
        require(isclose(size[0] / size[1], source[0] / source[1], rel_tol=.01), "aspect")
        rgb = np.asarray(color, dtype=np.float32) / 255
        expected = rgb[:, None, None] if rgb.shape == (3,) else rgb.transpose(2, 0, 1)
        require((data["images"][i] == expected).all(), "image binding")
        k = data["intrinsics"][i].astype(float)
        pose = data["camera_to_world"][i].astype(float)
        require(k[0, 0] > 0 and k[1, 1] > 0, "focal length")
        # Dense self-consistency is necessary but says nothing about agreement
        # across views. Rust separately checks the externally supplied matches.
        z = data["depth"][i].astype(float)
        local = np.stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z), axis=-1)
        world = local @ pose[:3, :3].T + pose[:3, 3]
        require(np.allclose(world, data["points"][i], rtol=1e-5, atol=1e-6), "dense geometry")
        views.append(dict(name=name, size=size, camera_to_world=pose.tolist(), intrinsics=k.tolist()))
    tracks = []
    for match in matches:
        track = []
        for i, x, y in match:
            require(0 <= i < n and 0 <= x < w and 0 <= y < h, "observation bounds")
            track.append(dict(view=i, pixel=[x, y], xyz=data["points"][i, y, x].tolist(),
                              rgb=np.rint(data["images"][i, :, y, x] * 255).astype(int).tolist()))
        tracks.append(track)
    return dict(grid=[w, h], views=views, tracks=tracks), data
