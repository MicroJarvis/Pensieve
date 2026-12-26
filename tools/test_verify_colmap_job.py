"""Unit tests of the independent checker. Never a capture or solver substitute."""
from contextlib import closing
import copy
import sqlite3
from pathlib import Path
import tempfile
import unittest

from colmap_views import NAMES
from recheck_colmap import pack
from verify_colmap_job import artifacts, database, residual


class Evidence(unittest.TestCase):
    def setUp(self):
        calibration = dict(width=800, height=600, model="PINHOLE", parameters=[720, 720, 400, 300])
        images, frames, points = [], [], []
        raw_images = bytearray(pack("Q", 8))
        raw_points = bytearray(pack("Q", 100))
        for i, name in enumerate(NAMES, 1):
            pose = dict(rotation_wxyz=[1, 0, 0, 0], translation=[-i, 0, 0])
            frames.append(dict(image_id=i, camera_id=12, world_to_camera=pose))
            xy = [[400+x-10*i, 300.5] for x in range(100)]
            images.append(dict(id=i, original=dict(path=f"images/{name}", width=800, height=600),
                               mask=None, keypoints=xy))
            raw_images += pack("I7dI", i, 1, 0, 0, 0, -i, 0, 0, 12) + name.encode() + b"\0" + pack("Q", 100)
            for x in range(100):
                raw_images += pack("ddQ", 400+x-10*i, 300.5, x+20)
        for x in range(100):
            track = [dict(image_id=i, keypoint_index=x) for i in range(1, 9)]
            points.append(dict(id=x+20, xyz=[x/10, 0, 72], error_px=0.5, observations=track, rgb=[1, 2, 3]))
            raw_points += pack("Q3d3BdQ", x+20, x/10, 0, 72, 1, 2, 3, 0.5, 8)
            raw_points += b"".join(pack("II", i, x) for i in range(1, 9))
        self.data = dict(version=1, source="COLMAP", source_version="4.2.0", scale="Unknown",
                         world_frame="RightHandedXRightYDownZForward",
                         cameras=[dict(id=12, calibration=calibration)], images=images, frames=frames, points=points)
        self.blobs = {"images.bin": raw_images, "points3D.bin": raw_points,
                      "cameras.bin": pack("QIiQQ4d", 1, 12, 1, 800, 600, 720, 720, 400, 300)}
        self.metrics = "8 100 800 0.5 0.5 0.5"

    def test_consistency(self):
        artifacts(self.data, self.blobs, self.metrics)
        for field, value in (("images", []), ("points", []), ("source_version", "4.2.00")):
            with self.assertRaises(ValueError):
                artifacts(self.data | {field: value}, self.blobs, self.metrics)
        for key in self.blobs:
            with self.assertRaises(ValueError):
                artifacts(self.data, self.blobs | {key: self.blobs[key][:-1]}, self.metrics)
        for summary in ("", self.metrics + " extra", "8 100 800 NaN 0.5 0.5", "8 100 800 0.5 0 0.5"):
            with self.assertRaises(ValueError):
                artifacts(self.data, self.blobs, summary)
        for field, value in (("error_px", 0), ("xyz", [0, 0, -1]), ("observations", [])):
            model = copy.deepcopy(self.data)
            model["points"][0][field] = value
            with self.assertRaises(ValueError):
                artifacts(model, self.blobs, self.metrics)
        self.assertAlmostEqual(residual(dict(rotation_wxyz=[1, 0, 0, 1], translation=[1, 0, 0]),
                                        [1, 2, 72], [390, 310]), 0)

    def test_database(self):
        names, cid, keys = artifacts(self.data, self.blobs, self.metrics)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unit.db"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE cameras(camera_id, model, width, height, params)")
                db.execute("INSERT INTO cameras VALUES(12, 1, 800, 600, ?)", (pack("4d", 720, 720, 400, 300),))
                db.execute("CREATE TABLE images(image_id, name, camera_id)")
                for table in ("keypoints", "descriptors"):
                    db.execute(f"CREATE TABLE {table}(image_id, rows, cols, data)")
                for table in ("matches", "two_view_geometries"):
                    db.execute(f"CREATE TABLE {table}(pair_id, rows, cols, data)")
                    for i in range(2, 9):
                        db.execute(f"INSERT INTO {table} VALUES(?, 1, 2, ?)", (2**31-1+i, pack("II", 0, 0)))
                for i, name in names.items():
                    db.execute("INSERT INTO images VALUES(?, ?, 12)", (i, name))
                    db.execute("INSERT INTO keypoints VALUES(?, 100, 2, ?)",
                               (i, b"".join(pack("ff", *xy) for xy in keys[i])))
                    db.execute("INSERT INTO descriptors VALUES(?, 100, 128, zeroblob(12800))", (i,))
                db.commit()
                database(path, names, cid, keys)
                for table in ("images", "keypoints", "descriptors", "matches", "two_view_geometries", "cameras"):
                    db.execute(f"ALTER TABLE {table} RENAME TO saved")
                    db.execute(f"CREATE TABLE {table} AS SELECT * FROM saved WHERE 0")
                    db.commit()
                    with self.assertRaises(ValueError):
                        database(path, names, cid, keys)
                    db.execute(f"DROP TABLE {table}")
                    db.execute(f"ALTER TABLE saved RENAME TO {table}")
                    db.commit()


if __name__ == "__main__":
    unittest.main()
