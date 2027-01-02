"""Offline adapter for the user's loopmap-local installation, job-local files only."""
import gc
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

VALID_DEVICES = ("auto", "mps", "cuda", "cpu")
_UNSET = object()


def resolve_device(requested=None, *, torch_module=_UNSET):
    raw = os.environ.get("PENSIEVE_LOOPMAP_DEVICE", "auto") if requested is None else requested
    if not isinstance(raw, str):
        raise ValueError(f"unsupported LoopMap device {raw!r}; expected one of auto, mps, cuda, cpu")
    mode = raw.strip().lower()
    if mode not in VALID_DEVICES:
        raise ValueError(f"unsupported LoopMap device {raw!r}; expected one of auto, mps, cuda, cpu")
    if mode == "cpu":
        return "cpu"
    if torch_module is _UNSET:
        try:
            import torch as torch_module
        except ImportError:
            torch_module = None
    mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())
    cuda_mod = getattr(torch_module, "cuda", None)
    cuda_ok = bool(cuda_mod is not None and cuda_mod.is_available())
    if mode == "auto":
        if mps_ok:
            return "mps"
        if cuda_ok:
            return "cuda"
        return "cpu"
    if mode == "mps":
        if not mps_ok:
            raise RuntimeError("LoopMap device 'mps' was requested, but PyTorch MPS is not available")
        return "mps"
    if not cuda_ok:
        raise RuntimeError("LoopMap device 'cuda' was requested, but PyTorch CUDA is not available")
    return "cuda"


def inference_options(device):
    if device == "cpu":
        return dict(accelerate="off", memory_efficient="off")
    return dict(accelerate="auto", memory_efficient="auto")


def release_device_cache(device, *, torch_module=None):
    gc.collect()
    if torch_module is None:
        return
    if device == "mps":
        mps = getattr(torch_module, "mps", None)
        if mps is not None:
            if hasattr(mps, "synchronize"):
                mps.synchronize()
            if hasattr(mps, "empty_cache"):
                mps.empty_cache()
    elif device == "cuda":
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None and cuda.is_available():
            if hasattr(cuda, "synchronize"):
                cuda.synchronize()
            if hasattr(cuda, "empty_cache"):
                cuda.empty_cache()


def samples(paths, arrays, width, height):
    poses, k, xyz = (arrays[key].astype(np.float64)
                     for key in ("camera_to_world", "intrinsics", "points"))
    n = len(paths)
    if (poses.shape != (n, 4, 4) or k.shape != (n, 3, 3) or xyz.shape != (n, height, width, 3)
            or not all(np.isfinite(a).all() for a in (poses, k, xyz))):
        raise ValueError("invalid LoopMap output")
    if "depth" in arrays:
        depth = np.asarray(arrays["depth"], dtype=np.float64)
        if depth.shape != (n, height, width) or not (np.isfinite(depth).all() and (depth > 0).all()):
            raise ValueError("invalid LoopMap depth")
    views = [dict(name=p.name, size=[width, height], camera_to_world=pose.tolist(),
                  intrinsics=intr.tolist()) for p, pose, intr in zip(paths, poses, k, strict=True)]
    rgb = [np.array(Image.open(path).convert("RGB")) for path in paths]

    def sample(i, x, y):
        return dict(view=i, pixel=[int(x), int(y)], xyz=xyz[i, y, x].tolist(),
                    rgb=rgb[i][y, x].tolist())

    # Select mutually consistent depths at projected pixels across non-degenerate views.
    # Skip near-zero baseline stationary pairs so handheld video pauses do not fail import.
    # The Rust importer independently checks poses, reprojection and the graph.
    used, tracks = set(), []
    observed = [False] * n
    stride = max(2, int(np.ceil(np.sqrt(width * height * max(1, n - 1) / 16000))))
    y, x = np.mgrid[1:height:stride, 1:width:stride].reshape(2, -1)
    saw_baseline = False

    def match_pair(i, j):
        nonlocal saw_baseline
        baseline = float(np.linalg.norm(poses[j, :3, 3] - poses[i, :3, 3]))
        p = (xyz[i, y, x] - poses[j, :3, 3]) @ poses[j, :3, :3]
        q = p @ k[j].T
        positive = q[:, 2] > 0
        u, v = np.rint(q[:, :2] / np.where(positive[:, None], q[:, 2:], 1)).astype(int).T
        valid = (
            (p[:, 2] > 0)
            & (baseline > 1e-4 * p[:, 2])
            & (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )
        if valid.any():
            saw_baseline = True
        added = 0
        for a, b, c, d, z in zip(x[valid], y[valid], u[valid], v[valid], p[valid, 2]):
            if (i, a, b) in used or (j, c, d) in used:
                continue
            if np.linalg.norm(xyz[i, b, a] - xyz[j, d, c]) > 0.1 * z:
                continue
            tracks.append([sample(i, a, b), sample(j, c, d)])
            used.update(((i, a, b), (j, c, d)))
            observed[i] = True
            observed[j] = True
            added += 1
        return added

    for i in range(n - 1):
        for j in range(i + 1, n):
            if match_pair(i, j) > 0:
                break
    for idx in range(n):
        if observed[idx]:
            continue
        for partner in range(idx - 1, -1, -1):
            if match_pair(idx, partner) > 0:
                break
    if not saw_baseline:
        raise ValueError("insufficient camera motion: all frames have near-zero baseline")
    if len(tracks) < 32:
        raise ValueError("insufficient cross-view depth support")
    return dict(grid=[width, height], views=views, tracks=tracks)


def main(base, folder, output, requested_device=None):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="6",
        PYTORCH_ENABLE_MPS_FALLBACK="1",
    )
    sys.path.insert(0, str(base / "repo"))
    try:
        import torch
    except ImportError:
        torch = None
    device = resolve_device(requested_device, torch_module=torch)
    opts = inference_options(device)
    print(
        f"loopmap-local: device={device} accelerate={opts['accelerate']} "
        f"memory_efficient={opts['memory_efficient']}",
        flush=True,
    )
    from loopmap.inference import LoopMapper, load_images

    paths = sorted(folder.glob("*.png"))
    width, height = Image.open(paths[0]).size
    images = load_images(paths, long_side=max(width, height), resize_policy="strict")
    model = None
    result = None
    try:
        model = LoopMapper.from_checkpoint(
            base / "model.safetensors",
            device=device,
            **opts,
        )
        result = model.loop(images, max_steps=8, adaptive_stopping=False).primary
        arrays = result.to_numpy()
    finally:
        result = None
        model = None
        images = None
        release_device_cache(device, torch_module=torch)
    with output.open("x") as stream:
        json.dump(samples(paths, arrays, width, height), stream, allow_nan=False)


def _cli(argv):
    if len(argv) not in (3, 4):
        raise ValueError("expected 3 or 4 arguments: base folder output [device]")
    base, folder, output = map(Path, argv[:3])
    requested_device = argv[3] if len(argv) == 4 else None
    main(base, folder, output, requested_device)


if __name__ == "__main__":
    _cli(sys.argv[1:])
