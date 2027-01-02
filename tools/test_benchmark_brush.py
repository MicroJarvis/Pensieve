#!/usr/bin/env python3
"""Unit tests for tools/benchmark_brush.py (COLMAP parsing, split hash, contact sheet)."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import tempfile
import unittest

import benchmark_brush as bb


def _write_synthetic_colmap(sparse_dir: Path) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)
    # 1 PINHOLE camera: 1000x500, fx=800, fy=800, cx=500, cy=250
    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<IiQQ", 1, 1, 1000, 500))
        f.write(struct.pack("<4d", 800.0, 800.0, 500.0, 250.0))

    # 3 cameras shifted along +X (in world space): Pc = Pw - C => tvec = (-cx, 0, 0)
    # 3D point at (0.0, 0.0, 4.0) projects cleanly into all 3 cameras with zc = 4.0 > 0.
    world_pt = (0.0, 0.0, 4.0)
    cams = [
        (1, "0000.jpg", (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        (2, "0001.jpg", (1.0, 0.0, 0.0, 0.0), (-0.5, 0.0, 0.0)),
        (3, "0002.jpg", (1.0, 0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
    ]
    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for iid, name, qvec, tvec in cams:
            f.write(struct.pack("<I", iid))
            f.write(struct.pack("<4d", *qvec))
            f.write(struct.pack("<3d", *tvec))
            f.write(struct.pack("<I", 1))
            f.write(name.encode("utf-8") + b"\x00")
            u = 800.0 * ((world_pt[0] + tvec[0]) / world_pt[2]) + 500.0
            v = 800.0 * ((world_pt[1] + tvec[1]) / world_pt[2]) + 250.0
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<ddQ", u, v, 42))

    with (sparse_dir / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<Q", 42))
        f.write(struct.pack("<3d", *world_pt))
        f.write(struct.pack("<3B", 120, 180, 240))
        f.write(struct.pack("<d", 0.25))
        f.write(struct.pack("<Q", 3))
        f.write(struct.pack("<6I", 1, 0, 2, 0, 3, 0))


class BenchmarkBrushTests(unittest.TestCase):
    def test_colmap_binary_roundtrip_and_reprojection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sparse = Path(tmp) / "sparse"
            _write_synthetic_colmap(sparse)
            cams = bb.read_cameras_bin(sparse / "cameras.bin")
            imgs = bb.read_images_bin(sparse / "images.bin")
            pts = bb.read_points3d_bin(sparse / "points3D.bin")

            self.assertEqual(len(cams), 1)
            self.assertEqual(len(imgs), 3)
            self.assertEqual(len(pts), 1)

            manifest, sizes, stats = bb.build_colmap_reconstruction_manifest(
                cameras=cams,
                selected_images=imgs,
                points3d=pts,
                train_image_ids={2, 3},
                long_side=512,
                min_train_observations=2,
            )
            self.assertEqual(sizes[1], (512, 256))
            self.assertEqual(stats["points_kept"], 1)
            self.assertEqual(stats["negative_depth_skipped"], 0)
            self.assertLess(stats["reproj_max_px"], 1e-9)
            # Eval image 1 must not contribute observations to initial sparse cloud.
            obs_ids = [o["image_id"] for o in manifest["points"][0]["observations"]]
            self.assertEqual(obs_ids, [2, 3])
            self.assertEqual(manifest["images"][0]["keypoints"], [])
            self.assertEqual(len(manifest["images"][1]["keypoints"]), 1)

    def test_uniform_sample_and_split_hash_determinism(self) -> None:
        idx = bb.uniform_sample_indices(344, 64)
        self.assertEqual(len(idx), 64)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[-1], 343)
        self.assertEqual(len(set(idx)), 64)

        train_ids, eval_ids = bb.split_train_eval(list(range(1, 65)), eval_stride=8)
        self.assertEqual(len(eval_ids), 8)
        self.assertEqual(len(train_ids), 56)
        self.assertEqual(eval_ids, [1, 9, 17, 25, 33, 41, 49, 57])

        h1 = bb.compute_split_sha256(train_ids, eval_ids, 512, 1000, 31)
        h2 = bb.compute_split_sha256(train_ids, eval_ids, 512, 1000, 31)
        h3 = bb.compute_split_sha256(train_ids, eval_ids, 512, 1000, 32)
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 64)

    def test_parse_macos_time_l(self) -> None:
        sample = """
        1.23 real 0.50 user 0.10 sys
          104857600  maximum resident set size
          209715200  peak memory footprint
        """
        rss, fp = bb.parse_macos_time_l(sample)
        self.assertAlmostEqual(rss, 100.0)
        self.assertAlmostEqual(fp, 200.0)

    def test_contact_sheet_generation(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = root / "gt_1.png"
            ren = root / "render_1.png"
            diff = root / "diff_1.png"
            Image.new("RGB", (64, 32), (10, 20, 30)).save(gt)
            Image.new("RGB", (64, 32), (40, 50, 60)).save(ren)
            Image.new("RGB", (64, 32), (120, 120, 120)).save(diff)

            out = root / "contact_sheet.png"
            res = bb.build_contact_sheet(
                [
                    {
                        "id": 1,
                        "psnr": 21.5,
                        "ssim": 0.875,
                        "gt_path": str(gt),
                        "render_path": str(ren),
                        "diff_path": str(diff),
                    }
                ],
                out,
                "office16 | test",
            )
            self.assertEqual(res, out)
            self.assertTrue(out.is_file())
            with Image.open(out) as sheet:
                self.assertGreater(sheet.width, 64 * 3)
                self.assertGreater(sheet.height, 32)


if __name__ == "__main__":
    unittest.main()
