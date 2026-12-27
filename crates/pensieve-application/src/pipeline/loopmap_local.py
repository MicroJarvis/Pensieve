"""Offline adapter for the user's loopmap-local installation, job-local files only."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def samples(paths, arrays, width, height):
    poses, k, xyz = (arrays[key].astype(np.float64)
                     for key in ("camera_to_world", "intrinsics", "points"))
    n = len(paths)
    if (poses.shape != (n, 4, 4) or k.shape != (n, 3, 3) or xyz.shape != (n, height, width, 3)
            or not all(np.isfinite(a).all() for a in (poses, k, xyz))):
        raise ValueError("invalid LoopMap output")
    views = [dict(name=p.name, size=[width, height], camera_to_world=pose.tolist(),
                  intrinsics=intr.tolist()) for p, pose, intr in zip(paths, poses, k, strict=True)]
    rgb = [np.array(Image.open(path).convert("RGB")) for path in paths]

    def sample(i, x, y):
        return dict(view=i, pixel=[int(x), int(y)], xyz=xyz[i, y, x].tolist(),
                    rgb=rgb[i][y, x].tolist())

    # Select mutually consistent depths at projected pixels in adjacent views.
    # The Rust importer independently checks poses, reprojection and the graph.
    used, tracks = set(), []
    for i in range(len(paths) - 1):
        j = i + 1
        stride = max(2, int(np.ceil(np.sqrt(width * height * (len(paths) - 1) / 16000))))
        y, x = np.mgrid[1:height:stride, 1:width:stride].reshape(2, -1)
        p = (xyz[i, y, x] - poses[j, :3, 3]) @ poses[j, :3, :3]
        q = p @ k[j].T
        positive = q[:, 2] > 0
        u, v = np.rint(q[:, :2] / np.where(positive[:, None], q[:, 2:], 1)).astype(int).T
        valid = (p[:, 2] > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        for a, b, c, d, z in zip(x[valid], y[valid], u[valid], v[valid], p[valid, 2]):
            if (i, a, b) in used or (j, c, d) in used:
                continue
            if np.linalg.norm(xyz[i, b, a] - xyz[j, d, c]) > 0.1 * z:
                continue
            tracks.append([sample(i, a, b), sample(j, c, d)])
            used.update(((i, a, b), (j, c, d)))
    if len(tracks) < 32:
        raise ValueError("insufficient cross-view depth support")
    return dict(grid=[width, height], views=views, tracks=tracks)


def main(base, folder, output):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="6")
    sys.path.insert(0, str(base / "repo"))
    from loopmap.inference import LoopMapper, load_images

    paths = sorted(folder.glob("*.png"))
    width, height = Image.open(paths[0]).size
    images = load_images(paths, long_side=max(width, height), resize_policy="strict")
    model = LoopMapper.from_checkpoint(base / "model.safetensors", device="cpu",
                                      accelerate="off", memory_efficient="off")
    arrays = model.loop(images, max_steps=8, adaptive_stopping=False).primary.to_numpy()
    with output.open("x") as stream:
        json.dump(samples(paths, arrays, width, height), stream, allow_nan=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
