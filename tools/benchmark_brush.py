#!/usr/bin/env python3
"""Benchmark manifest builder and outer runner for Pensieve Brush evaluations.

Uses Python 3.11+ standard library (`struct`, `hashlib`, `json`, `subprocess`)
for COLMAP binary parsing and metrics collection, plus Pillow (if present) for
deterministic image resizing and contact-sheet generation. Zero LPIPS.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import time
from typing import Any

BENCHMARK_SCHEMA = 1
COLMAP_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    4: ("OPENCV", 8),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    qvec: tuple[float, float, float, float]
    tvec: tuple[float, float, float]
    camera_id: int
    name: str
    points2d: list[tuple[float, float, int]]


@dataclass(frozen=True)
class ColmapPoint3D:
    point_id: int
    xyz: tuple[float, float, float]
    rgb: tuple[int, int, int]
    error: float
    track: list[tuple[int, int]]


def read_cameras_bin(path: Path) -> dict[int, ColmapCamera]:
    raw = path.read_bytes()
    offset = 0
    (count,) = struct.unpack_from("<Q", raw, offset)
    offset += 8
    cameras: dict[int, ColmapCamera] = {}
    for _ in range(count):
        camera_id, model_id, width, height = struct.unpack_from("<IiQQ", raw, offset)
        offset += 24
        if camera_id == 0xFFFFFFFF:
            raise ValueError(f"reserved camera_id in {path}")
        if model_id not in COLMAP_MODELS:
            raise ValueError(f"unsupported COLMAP camera model_id={model_id} in {path}")
        model_name, num_params = COLMAP_MODELS[model_id]
        params = struct.unpack_from(f"<{num_params}d", raw, offset)
        offset += 8 * num_params
        if not all(math.isfinite(p) for p in params):
            raise ValueError(f"non-finite intrinsics for camera {camera_id}")
        cameras[camera_id] = ColmapCamera(
            camera_id=camera_id,
            model=model_name,
            width=int(width),
            height=int(height),
            params=tuple(float(p) for p in params),
        )
    if offset != len(raw):
        raise ValueError(f"trailing bytes in {path}: parsed {offset}/{len(raw)}")
    return cameras


def read_images_bin(path: Path) -> list[ColmapImage]:
    raw = path.read_bytes()
    offset = 0
    (count,) = struct.unpack_from("<Q", raw, offset)
    offset += 8
    images: list[ColmapImage] = []
    for _ in range(count):
        (image_id,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        if image_id == 0xFFFFFFFF:
            raise ValueError(f"reserved image_id in {path}")
        qvec = struct.unpack_from("<4d", raw, offset)
        offset += 32
        tvec = struct.unpack_from("<3d", raw, offset)
        offset += 24
        (camera_id,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        nul = raw.index(b"\x00", offset)
        name = raw[offset:nul].decode("utf-8")
        offset = nul + 1
        (num_pts2d,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        pts2d: list[tuple[float, float, int]] = []
        for _ in range(num_pts2d):
            x, y, pid = struct.unpack_from("<ddQ", raw, offset)
            offset += 24
            pts2d.append((float(x), float(y), int(pid)))
        images.append(
            ColmapImage(
                image_id=image_id,
                qvec=tuple(float(v) for v in qvec),
                tvec=tuple(float(v) for v in tvec),
                camera_id=camera_id,
                name=name,
                points2d=pts2d,
            )
        )
    if offset != len(raw):
        raise ValueError(f"trailing bytes in {path}: parsed {offset}/{len(raw)}")
    return images


def read_points3d_bin(path: Path) -> list[ColmapPoint3D]:
    raw = path.read_bytes()
    offset = 0
    (count,) = struct.unpack_from("<Q", raw, offset)
    offset += 8
    points: list[ColmapPoint3D] = []
    for _ in range(count):
        (point_id,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        xyz = struct.unpack_from("<3d", raw, offset)
        offset += 24
        rgb = struct.unpack_from("<3B", raw, offset)
        offset += 3
        (error,) = struct.unpack_from("<d", raw, offset)
        offset += 8
        (track_len,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        track_flat = struct.unpack_from(f"<{2 * track_len}I", raw, offset)
        offset += 8 * track_len
        track = [
            (int(track_flat[2 * i]), int(track_flat[2 * i + 1]))
            for i in range(track_len)
        ]
        points.append(
            ColmapPoint3D(
                point_id=int(point_id),
                xyz=tuple(float(v) for v in xyz),
                rgb=(int(rgb[0]), int(rgb[1]), int(rgb[2])),
                error=float(error),
                track=track,
            )
        )
    if offset != len(raw):
        raise ValueError(f"trailing bytes in {path}: parsed {offset}/{len(raw)}")
    return points


def qvec_to_rotmat(qvec: tuple[float, float, float, float]) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Hamilton WXYZ quaternion matching COLMAP and pensieve_scene::Pose::from_colmap."""
    w, x, y, z = qvec
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError(f"invalid quaternion norm: {qvec}")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def project_world_point(
    xyz: tuple[float, float, float],
    qvec: tuple[float, float, float, float],
    tvec: tuple[float, float, float],
    camera: ColmapCamera,
) -> tuple[float, float, float]:
    """Project world point into camera space (Pc = R Pw + t) and pixel coordinates."""
    r = qvec_to_rotmat(qvec)
    xc = r[0][0] * xyz[0] + r[0][1] * xyz[1] + r[0][2] * xyz[2] + tvec[0]
    yc = r[1][0] * xyz[0] + r[1][1] * xyz[1] + r[1][2] * xyz[2] + tvec[1]
    zc = r[2][0] * xyz[0] + r[2][1] * xyz[1] + r[2][2] * xyz[2] + tvec[2]
    if zc <= 0.0:
        return (math.nan, math.nan, zc)
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params
        fx = fy = f
    else:
        fx, fy, cx, cy = camera.params[:4]
    u = fx * (xc / zc) + cx
    v = fy * (yc / zc) + cy
    return (u, v, zc)


def target_grid_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    """Match Pensieve/LoopMap multiple-of-16 grid sizing."""
    blocks = max(1, long_side // 16)
    longest = max(width, height)
    w = max(1, round(width * blocks / longest)) * 16
    h = max(1, round(height * blocks / longest)) * 16
    return (int(w), int(h))


def scale_camera(camera: ColmapCamera, new_w: int, new_h: int) -> ColmapCamera:
    sx = new_w / camera.width
    sy = new_h / camera.height
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params
        # Promote to PINHOLE if sx != sy to preserve exact aspect scaling.
        if abs(sx - sy) > 1e-9:
            return ColmapCamera(
                camera_id=camera.camera_id,
                model="PINHOLE",
                width=new_w,
                height=new_h,
                params=(f * sx, f * sy, cx * sx, cy * sy),
            )
        return ColmapCamera(
            camera_id=camera.camera_id,
            model="SIMPLE_PINHOLE",
            width=new_w,
            height=new_h,
            params=(f * sx, cx * sx, cy * sy),
        )
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params
        return ColmapCamera(
            camera_id=camera.camera_id,
            model="PINHOLE",
            width=new_w,
            height=new_h,
            params=(fx * sx, fy * sy, cx * sx, cy * sy),
        )
    if camera.model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
        return ColmapCamera(
            camera_id=camera.camera_id,
            model="OPENCV",
            width=new_w,
            height=new_h,
            params=(fx * sx, fy * sy, cx * sx, cy * sy, k1, k2, p1, p2),
        )
    raise ValueError(f"unsupported camera model: {camera.model}")


def uniform_sample_indices(total: int, count: int) -> list[int]:
    if count <= 0 or count > total:
        raise ValueError(f"cannot sample {count} frames from {total}")
    if count == total:
        return list(range(total))
    if count == 1:
        return [0]
    indices = [round(i * (total - 1) / (count - 1)) for i in range(count)]
    if len(set(indices)) != count:
        raise ValueError(f"duplicate indices in uniform sampling ({count}/{total})")
    return indices


def split_train_eval(ordered_ids: list[int], eval_stride: int = 8) -> tuple[list[int], list[int]]:
    if eval_stride < 2:
        raise ValueError("eval_stride must be >= 2")
    eval_ids = [img_id for idx, img_id in enumerate(ordered_ids) if idx % eval_stride == 0]
    train_ids = [img_id for idx, img_id in enumerate(ordered_ids) if idx % eval_stride != 0]
    if not train_ids or not eval_ids:
        raise ValueError("train/eval split produced an empty partition")
    return train_ids, eval_ids


def compute_split_sha256(
    train_image_ids: list[int],
    eval_image_ids: list[int],
    long_side: int,
    steps: int,
    seed: int,
) -> str:
    canonical = {
        "eval_image_ids": eval_image_ids,
        "long_side": long_side,
        "seed": seed,
        "steps": steps,
        "train_image_ids": train_image_ids,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_colmap_reconstruction_manifest(
    cameras: dict[int, ColmapCamera],
    selected_images: list[ColmapImage],
    points3d: list[ColmapPoint3D],
    train_image_ids: set[int],
    long_side: int,
    min_train_observations: int = 2,
) -> tuple[dict[str, Any], dict[int, tuple[int, int]], dict[str, Any]]:
    """Convert a COLMAP subset into a validated Pensieve Manifest v1 dictionary."""
    used_cam_ids = sorted({img.camera_id for img in selected_images})
    scaled_cameras: dict[int, ColmapCamera] = {}
    target_sizes: dict[int, tuple[int, int]] = {}
    for cid in used_cam_ids:
        cam = cameras[cid]
        new_w, new_h = target_grid_size(cam.width, cam.height, long_side)
        scaled_cameras[cid] = scale_camera(cam, new_w, new_h)
        target_sizes[cid] = (new_w, new_h)

    selected_by_id = {img.image_id: img for img in selected_images}
    keypoints_by_image: dict[int, list[list[float]]] = {
        img.image_id: [] for img in selected_images
    }
    manifest_points: list[dict[str, Any]] = []
    reproj_errors_px: list[float] = []
    negative_depth_skipped = 0

    for pt in points3d:
        if not all(math.isfinite(v) for v in pt.xyz) or not math.isfinite(pt.error) or pt.error < 0.0:
            continue
        # Only keep observations from training views so held-out eval frames never
        # leak into the initial sparse SfM cloud.
        per_image_best: dict[int, tuple[float, float, float]] = {}
        for img_id, kp_idx in pt.track:
            if img_id not in train_image_ids or img_id not in selected_by_id:
                continue
            img = selected_by_id[img_id]
            if kp_idx < 0 or kp_idx >= len(img.points2d):
                continue
            orig_cam = cameras[img.camera_id]
            sc_cam = scaled_cameras[img.camera_id]
            u, v, zc = project_world_point(pt.xyz, img.qvec, img.tvec, sc_cam)
            if not (math.isfinite(zc) and zc > 0.0):
                negative_depth_skipped += 1
                continue
            ox, oy, _ = img.points2d[kp_idx]
            sx = sc_cam.width / orig_cam.width
            sy = sc_cam.height / orig_cam.height
            kx = ox * sx
            ky = oy * sy
            if not (0.0 <= kx < sc_cam.width and 0.0 <= ky < sc_cam.height):
                continue
            err = math.hypot(u - kx, v - ky)
            if not math.isfinite(err):
                continue
            prev = per_image_best.get(img_id)
            if prev is None or err < prev[0]:
                per_image_best[img_id] = (err, kx, ky)

        if len(per_image_best) < min_train_observations:
            continue

        observations: list[dict[str, int]] = []
        for img_id in sorted(per_image_best):
            err, kx, ky = per_image_best[img_id]
            kp_list = keypoints_by_image[img_id]
            kp_index = len(kp_list)
            kp_list.append([kx, ky])
            observations.append({"image_id": img_id, "keypoint_index": kp_index})
            reproj_errors_px.append(err)

        manifest_points.append(
            {
                "id": pt.point_id,
                "xyz": list(pt.xyz),
                "rgb": list(pt.rgb),
                "error_px": pt.error,
                "observations": observations,
            }
        )

    if not manifest_points or not reproj_errors_px:
        raise ValueError("COLMAP conversion produced zero valid 3D points")

    reproj_errors_px.sort()
    median_px = reproj_errors_px[len(reproj_errors_px) // 2]
    p95_px = reproj_errors_px[min(len(reproj_errors_px) - 1, int(len(reproj_errors_px) * 0.95))]
    max_px = reproj_errors_px[-1]
    if median_px > 5.0:
        raise ValueError(
            f"COLMAP reprojection sanity check failed: median={median_px:.3f}px > 5.0px"
        )

    manifest_cameras = [
        {
            "id": cam.camera_id,
            "calibration": {
                "width": cam.width,
                "height": cam.height,
                "model": cam.model,
                "parameters": list(cam.params),
            },
        }
        for cam in (scaled_cameras[cid] for cid in used_cam_ids)
    ]
    manifest_images = []
    manifest_frames = []
    for img in selected_images:
        w, h = target_sizes[img.camera_id]
        stem = Path(img.name).stem
        rel_path = f"images/{stem}.png"
        manifest_images.append(
            {
                "id": img.image_id,
                "original": {"path": rel_path, "width": w, "height": h},
                "mask": None,
                "keypoints": keypoints_by_image[img.image_id],
            }
        )
        manifest_frames.append(
            {
                "image_id": img.image_id,
                "camera_id": img.camera_id,
                "world_to_camera": {
                    "rotation_wxyz": list(img.qvec),
                    "translation": list(img.tvec),
                },
            }
        )

    reconstruction_manifest = {
        "version": 1,
        "source": "COLMAP",
        "source_version": "colmap-binary-v1",
        "world_frame": "RightHandedXRightYDownZForward",
        "scale": "Unknown",
        "images": manifest_images,
        "cameras": manifest_cameras,
        "frames": manifest_frames,
        "points": manifest_points,
    }
    stats = {
        "points_kept": len(manifest_points),
        "observations_kept": len(reproj_errors_px),
        "negative_depth_skipped": negative_depth_skipped,
        "reproj_median_px": round(median_px, 4),
        "reproj_p95_px": round(p95_px, 4),
        "reproj_max_px": round(max_px, 4),
    }
    return reconstruction_manifest, target_sizes, stats


def prepare_colmap_manifest(args: argparse.Namespace) -> Path:
    from PIL import Image

    sparse_dir = Path(args.sparse_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    staged_images_dir = out_dir / "images"
    staged_images_dir.mkdir(parents=True, exist_ok=True)

    cameras = read_cameras_bin(sparse_dir / "cameras.bin")
    all_images = read_images_bin(sparse_dir / "images.bin")
    all_images.sort(key=lambda img: img.name)
    points3d = read_points3d_bin(sparse_dir / "points3D.bin")

    count = args.max_frames if args.max_frames is not None else len(all_images)
    indices = uniform_sample_indices(len(all_images), count)
    selected_images = [all_images[i] for i in indices]
    ordered_ids = [img.image_id for img in selected_images]
    train_ids, eval_ids = split_train_eval(ordered_ids, eval_stride=args.eval_stride)

    recon_manifest, target_sizes, stats = build_colmap_reconstruction_manifest(
        cameras=cameras,
        selected_images=selected_images,
        points3d=points3d,
        train_image_ids=set(train_ids),
        long_side=args.long_side,
        min_train_observations=args.min_train_observations,
    )

    first_cam = cameras[selected_images[0].camera_id]
    source_hw = [first_cam.height, first_cam.width]

    for img in selected_images:
        src_path = images_dir / img.name
        if not src_path.is_file():
            raise FileNotFoundError(f"missing source image: {src_path}")
        dst_path = staged_images_dir / f"{Path(img.name).stem}.png"
        w, h = target_sizes[img.camera_id]
        with Image.open(src_path) as pil_img:
            rgb = pil_img.convert("RGB")
            if rgb.size != (w, h):
                rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
            rgb.save(dst_path, format="PNG")

    recon_path = out_dir / "reconstruction.json"
    recon_bytes = json.dumps(recon_manifest, separators=(",", ":")).encode("utf-8")
    recon_path.write_bytes(recon_bytes)

    manifest = {
        "schema": BENCHMARK_SCHEMA,
        "dataset": args.dataset,
        "scene": args.scene,
        "pose_source": "colmap",
        "photos_dir": None,
        "reconstruction_root": str(out_dir),
        "reconstruction_json": str(recon_path),
        "source_hw": source_hw,
        "train_image_ids": train_ids,
        "eval_image_ids": eval_ids,
        "long_side": args.long_side,
        "steps": args.steps,
        "seed": args.seed,
        "export_ply": not args.no_export_ply,
        "metadata": {
            "source_images_dir": str(images_dir),
            "source_sparse_dir": str(sparse_dir),
            "total_source_images": len(all_images),
            "selected_names": [img.name for img in selected_images],
            "eval_names": [
                img.name for idx, img in enumerate(selected_images) if idx % args.eval_stride == 0
            ],
            "colmap_stats": stats,
            "split_sha256": compute_split_sha256(
                train_ids, eval_ids, args.long_side, args.steps, args.seed
            ),
        },
    }
    return write_manifest_and_sha(out_dir, manifest)


def prepare_loopmap_manifest(args: argparse.Namespace) -> Path:
    from PIL import Image

    photos_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    photo_paths = sorted(
        p
        for p in photos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(photo_paths) < 3 or len(photo_paths) > 64:
        raise ValueError(f"LoopMap expects 3..64 images in {photos_dir}, found {len(photo_paths)}")
    if args.max_frames is not None and len(photo_paths) != args.max_frames:
        raise ValueError(
            f"expected {args.max_frames} images in {photos_dir}, found {len(photo_paths)}"
        )

    with Image.open(photo_paths[0]) as first_img:
        w, h = first_img.size
    source_hw = [h, w]

    # LoopMap Profile::LocalJob assigns 1-based dense IDs in sorted filename order.
    ordered_ids = list(range(1, len(photo_paths) + 1))
    train_ids, eval_ids = split_train_eval(ordered_ids, eval_stride=args.eval_stride)

    manifest = {
        "schema": BENCHMARK_SCHEMA,
        "dataset": args.dataset,
        "scene": args.scene,
        "pose_source": "loopmap",
        "photos_dir": str(photos_dir),
        "reconstruction_root": None,
        "reconstruction_json": None,
        "source_hw": source_hw,
        "train_image_ids": train_ids,
        "eval_image_ids": eval_ids,
        "long_side": args.long_side,
        "steps": args.steps,
        "seed": args.seed,
        "export_ply": not args.no_export_ply,
        "metadata": {
            "source_images_dir": str(photos_dir),
            "selected_names": [p.name for p in photo_paths],
            "eval_names": [
                p.name for idx, p in enumerate(photo_paths) if idx % args.eval_stride == 0
            ],
            "split_sha256": compute_split_sha256(
                train_ids, eval_ids, args.long_side, args.steps, args.seed
            ),
        },
    }
    return write_manifest_and_sha(out_dir, manifest)


def write_manifest_and_sha(out_dir: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = out_dir / "manifest.json"
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path.write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    (out_dir / "manifest.sha256").write_text(f"{digest}  manifest.json\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": digest,
                "split_sha256": manifest["metadata"]["split_sha256"],
                "train_views": len(manifest["train_image_ids"]),
                "eval_views": len(manifest["eval_image_ids"]),
            }
        )
    )
    return manifest_path


def parse_macos_time_l(stderr_text: str) -> tuple[float | None, float | None]:
    """Parse `/usr/bin/time -l` output for RSS and physical memory footprint in MiB."""
    rss_match = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    fp_match = re.search(r"(\d+)\s+peak memory footprint", stderr_text)
    mib = 1024.0 * 1024.0
    rss_mib = (int(rss_match.group(1)) / mib) if rss_match else None
    fp_mib = (int(fp_match.group(1)) / mib) if fp_match else None
    return rss_mib, fp_mib


def build_contact_sheet(
    per_view: list[dict[str, Any]],
    out_path: Path,
    header_text: str,
) -> Path | None:
    if not per_view:
        return None
    from PIL import Image, ImageDraw

    rows: list[tuple[str, Image.Image, Image.Image, Image.Image]] = []
    for entry in per_view:
        gt = Image.open(entry["gt_path"]).convert("RGB")
        ren = Image.open(entry["render_path"]).convert("RGB")
        diff = Image.open(entry["diff_path"]).convert("RGB")
        psnr = entry.get("psnr")
        ssim = entry.get("ssim")
        psnr_s = f"{psnr:.2f} dB" if isinstance(psnr, (int, float)) else "N/A"
        ssim_s = f"{ssim:.4f}" if isinstance(ssim, (int, float)) else "N/A"
        caption = f"view {entry['id']}  |  GT  /  Render  /  4x |Diff|  |  PSNR={psnr_s}  SSIM={ssim_s}"
        rows.append((caption, gt, ren, diff))

    tile_w, tile_h = rows[0][1].size
    pad = 8
    header_h = 34
    row_label_h = 22
    sheet_w = pad + 3 * tile_w + 2 * pad + pad
    sheet_h = header_h + len(rows) * (row_label_h + tile_h + pad) + pad

    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (sheet_w, header_h)], fill=(32, 36, 44))
    draw.text((pad, 10), header_text, fill=(240, 244, 248))

    y = header_h + pad // 2
    for caption, gt, ren, diff in rows:
        draw.text((pad, y + 3), caption, fill=(215, 222, 232))
        y += row_label_h
        x = pad
        for tile in (gt, ren, diff):
            if tile.size != (tile_w, tile_h):
                tile = tile.resize((tile_w, tile_h), Image.Resampling.BICUBIC)
            canvas.paste(tile, (x, y))
            x += tile_w + pad
        y += tile_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def resolve_git_commit(explicit_commit: str | None) -> str:
    if explicit_commit:
        return explicit_commit
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        )
    except Exception:
        return "unknown"


def run_benchmark(args: argparse.Namespace) -> int:
    cli_bin = Path(args.cli_bin).resolve()
    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    split_sha256 = compute_split_sha256(
        manifest["train_image_ids"],
        manifest["eval_image_ids"],
        manifest["long_side"],
        manifest["steps"],
        manifest["seed"],
    )
    commit = resolve_git_commit(args.commit)

    cmd = [str(cli_bin), "benchmark", "--manifest", str(manifest_path), "--out", str(out_dir)]
    if args.budget:
        cmd.extend(["--budget", args.budget])
    use_macos_time = platform.system() == "Darwin" and Path("/usr/bin/time").is_file()
    exec_cmd = ["/usr/bin/time", "-l", *cmd] if use_macos_time else cmd

    wall_start = time.monotonic()
    proc = subprocess.run(exec_cmd, capture_output=True, text=True, check=False)
    wall_ms = round((time.monotonic() - wall_start) * 1000)

    (out_dir / "cli_stderr.log").write_text(proc.stderr, encoding="utf-8")
    (out_dir / "cli_stdout.log").write_text(proc.stdout, encoding="utf-8")

    rss_mib, phys_fp_mib = parse_macos_time_l(proc.stderr) if use_macos_time else (None, None)

    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    rust_payload: dict[str, Any] = {}
    parse_error: str | None = None
    if stdout_lines:
        try:
            rust_payload = json.loads(stdout_lines[-1])
        except json.JSONDecodeError as exc:
            parse_error = f"invalid CLI JSON output: {exc}"
    else:
        parse_error = f"empty CLI stdout (exit={proc.returncode})"

    failed = proc.returncode != 0 or parse_error is not None or rust_payload.get("status") != "ok"
    failure_reason = None
    if failed:
        failure_reason = (
            parse_error
            or rust_payload.get("message")
            or rust_payload.get("failure_reason")
            or f"pensieve-cli exited with code {proc.returncode}"
        )

    contact_sheet_path: Path | None = None
    if not failed:
        psnr_m = rust_payload.get("psnr_mean")
        psnr_p = rust_payload.get("psnr_p50")
        ssim_m = rust_payload.get("ssim_mean")
        ssim_p = rust_payload.get("ssim_p50")
        header = (
            f"{manifest['scene']} | commit={commit[:8]} | steps={rust_payload.get('steps')} | "
            f"PSNR={psnr_m:.2f}/{psnr_p:.2f} dB | SSIM={ssim_m:.4f}/{ssim_p:.4f} | "
            f"G={rust_payload.get('gaussian_initial')}->{rust_payload.get('gaussian_final')} | "
            f"train={rust_payload.get('train_ms')}ms"
        )
        contact_sheet_path = build_contact_sheet(
            rust_payload.get("per_view", []),
            out_dir / "previews" / "contact_sheet.png",
            header,
        )

    host_peak_mib = (
        round(rss_mib, 2)
        if rss_mib is not None
        else round(float(rust_payload.get("ledger_host_peak_mib", 0.0)), 2)
    )
    gpu_peak_mib = round(float(rust_payload.get("ledger_gpu_peak_mib", 0.0)), 2)
    phys_footprint_peak_mib = round(phys_fp_mib, 2) if phys_fp_mib is not None else None

    record = {
        "commit": commit,
        "dataset": manifest["dataset"],
        "scene": manifest["scene"],
        "manifest_sha256": manifest_sha256,
        "split_sha256": split_sha256,
        "pose_source": manifest["pose_source"],
        "train_views": rust_payload.get("train_views", len(manifest["train_image_ids"])),
        "eval_views": rust_payload.get("eval_views", len(manifest["eval_image_ids"])),
        "source_hw": rust_payload.get("source_hw", manifest.get("source_hw")),
        "inference_hw": rust_payload.get("inference_hw"),
        "seed": manifest["seed"],
        "backend": rust_payload.get("backend"),
        "adapter": rust_payload.get("adapter"),
        "steps": rust_payload.get("steps", manifest["steps"]),
        "loopmap_ms": rust_payload.get("loopmap_ms", 0),
        "train_ms": rust_payload.get("train_ms", 0),
        "eval_ms": rust_payload.get("eval_ms", 0),
        "total_ms": rust_payload.get("total_ms", wall_ms),
        "wall_ms": wall_ms,
        "steps_per_s": round(float(rust_payload.get("steps_per_s", 0.0)), 3),
        "host_peak_mib": host_peak_mib,
        "gpu_peak_mib": gpu_peak_mib,
        "phys_footprint_peak_mib": phys_footprint_peak_mib,
        "ledger_host_peak_mib": round(float(rust_payload.get("ledger_host_peak_mib", 0.0)), 2),
        "gaussian_initial": rust_payload.get("gaussian_initial"),
        "gaussian_final": rust_payload.get("gaussian_final"),
        "sh_count": rust_payload.get("sh_count"),
        "loss_initial": rust_payload.get("loss_initial"),
        "loss_final": rust_payload.get("loss_final"),
        "psnr_mean": rust_payload.get("psnr_mean"),
        "psnr_p50": rust_payload.get("psnr_p50"),
        "ssim_mean": rust_payload.get("ssim_mean"),
        "ssim_p50": rust_payload.get("ssim_p50"),
        "per_view": rust_payload.get("per_view", []),
        "preview_dir": str(out_dir / "previews"),
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        "evaluation_archive": rust_payload.get("evaluation_archive"),
        "export_ply": rust_payload.get("export_ply"),
        "status": "failed" if failed else "succeeded",
        "failure_reason": failure_reason,
    }

    result_path = out_dir / "benchmark.json"
    result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    prep = sub.add_parser("prepare-manifest", help="Generate fixed benchmark manifest")
    prep.add_argument("--pose-source", choices=("colmap", "loopmap"), required=True)
    prep.add_argument("--dataset", required=True)
    prep.add_argument("--scene", required=True)
    prep.add_argument("--images-dir", required=True)
    prep.add_argument("--sparse-dir", default=None)
    prep.add_argument("--out-dir", required=True)
    prep.add_argument("--max-frames", type=int, default=None)
    prep.add_argument("--eval-stride", type=int, default=8)
    prep.add_argument("--long-side", type=int, default=512)
    prep.add_argument("--steps", type=int, default=1000)
    prep.add_argument("--seed", type=int, default=31)
    prep.add_argument("--min-train-observations", type=int, default=2)
    prep.add_argument("--no-export-ply", action="store_true")

    run_p = sub.add_parser("run", help="Run pensieve-cli benchmark and collect metrics")
    run_p.add_argument("--cli-bin", required=True)
    run_p.add_argument("--manifest", required=True)
    run_p.add_argument("--out-dir", required=True)
    run_p.add_argument("--commit", default=None)
    run_p.add_argument("--budget", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcommand == "prepare-manifest":
        if args.pose_source == "colmap":
            if not args.sparse_dir:
                raise SystemExit("--sparse-dir is required for pose-source=colmap")
            prepare_colmap_manifest(args)
        else:
            prepare_loopmap_manifest(args)
        return 0
    if args.subcommand == "run":
        return run_benchmark(args)
    raise SystemExit(f"unknown subcommand: {args.subcommand}")


if __name__ == "__main__":
    sys.exit(main())
