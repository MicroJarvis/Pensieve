"""Mutate actual #122 captures. Called by recheck_colmap.py on every replay."""
import json


def controls(records, big, verify):
    def reject(label, rows):
        try:
            verify(rows, big)
        except ValueError:
            print("Rejected", label)
        else:
            raise ValueError(f"accepted forged evidence: {label}")

    reject("missing negative", records[:-1])
    reject("duplicated negative", records[:-1] + [records[2]])
    reject("extra record", records + [records[0]])
    reject("wrong order", records[::-1])
    name, code, out, err = records[0]

    def replace(label, payload, status=code, stderr=err):
        reject(label, [(name, status, payload, stderr)] + records[1:])

    replace("truncated manifest", out[:-1])
    replace("duplicate field", '{"version":1,' + out[1:])
    replace("pass marker", "PASS #122")
    replace("extra stdout", out + "{}")
    replace("wrong positive exit", out, 2)
    replace("false positive exit", out, False)
    replace("unexpected stderr", out, stderr="warning\n")
    for path, value in [
        (("version",), True), (("source",), "GLOMAP"), (("scale",), None),
        (("cameras", 0, "calibration", "model"), "PINHOLE"),
        (("cameras", 0, "calibration", "parameters", 7), 0.),
        (("frames", 1, "world_to_camera", "rotation_wxyz", 3), 0.),
        (("frames", 1, "world_to_camera", "translation", 1), 0.),
        (("frames", 2, "camera_id"), 20),
        (("images", 0, "original", "path"), "images/c.png"),
        (("images", 0, "mask"), None), (("images", 1, "keypoints", 0, 1), 3.),
        (("points", 0, "observations", 1, "keypoint_index"), 0),
        (("points", 1, "id"), big - 1), (("points", 0, "rgb", 2), 127),
        (("points", 1, "xyz", 0), 1.), (("points", 1, "error_px"), .1),
    ]:
        actual = target = json.loads(out)
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        replace(f"forged {path}", json.dumps(actual))
    for table in ("cameras", "images", "frames", "points"):
        actual = json.loads(out)
        actual[table].pop()
        replace("short " + table, json.dumps(actual))
    label, code, _, err = records[2]
    for status, stdout, stderr in [(0, "", err), (1, "", err), (code, out, err),
                                   (code, "", err[:-1]), (code, "", records[3][3])]:
        reject(f"negative result {status}/{len(stdout)}/{stderr.strip()}",
               records[:2] + [(label, status, stdout, stderr)] + records[3:])
