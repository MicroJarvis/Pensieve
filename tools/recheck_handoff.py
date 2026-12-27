"""#126 local synthetic wizard replay. Python 3.11+, no solver or training."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from recheck_colmap import (ROOT, IMG, MASK, PHOTO, PTS, expected, fixture, pack,
                            patch, require, strict_object)
from recheck_loopmap import PHOTOS, fixture as analytic_scene, png, samples
from test_recheck_loopmap import compare as compare_model, expected as expected_loopmap

BIG = 2**64 - 17
THEMES = {"Light": 248, "Dark": 27}


def tables(outlier):
    files = fixture(BIG)
    if outlier:
        # Link the unmatched, off-axis measurement on image 7 to the second point.
        files[IMG] = files[IMG].replace(pack("Q", 2**64 - 1), pack("Q", BIG))
        files[PTS] = patch(files[PTS], len(files[PTS]) - 24, "Q", 3) + pack("II", 7, 0)
    return files


def fingerprint(files):
    h = hashlib.sha256()
    for name, data in sorted(files.items()):
        h.update(name.encode() + b"\0" + pack("Q", len(data)) + data)
    return h.hexdigest()


def fixtures():
    payload, matches = analytic_scene("original")
    files = {"images/" + name: png(*photo) for name, photo in PHOTOS.items()}
    files["samples.json"] = json.dumps(samples(payload, PHOTOS, matches, 32), allow_nan=False).encode()
    yield "loopmap", files
    for name in ["masked", "outlier", "bad-mask", "bad-map"]:
        files = tables(name == "outlier")
        if name == "bad-mask":
            files[MASK] = files[PHOTO]
        if name == "bad-map":
            files[IMG] = patch(files[IMG], 68, "I", 44)
        yield name, files


TESTS = {
    "identity": "handoff::tests::identity_is_local_and_expiry_revokes_even_after_confirmation",
    "application": "handoff::tests::handoff_capture",
    "ui": "inspection::tests::click_replay",
}


def capture(out, cpu_only, release):
    for name, files in fixtures():
        for path, data in files.items():
            target = out / name / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    cargo = ["cargo", "test", "--offline", "--locked", "--target", "aarch64-apple-darwin"]
    cargo.extend(["-p", "pensieve-application", "-p", "pensieve-ui"] if cpu_only else ["--workspace"])
    if release:
        cargo.append("--release")
    env = {**os.environ, "PENSIEVE_REPLAY_126": str(out)}
    env.pop("PENSIEVE_METAL", None)
    for name, test in TESTS.items():
        flags = [] if name == "identity" else ["--ignored"]
        cmd = [*cargo, "--lib", "--", "--exact", test, *flags, "--nocapture", "--test-threads=1"]
        log = out / (name + ".log")
        with log.open("wb") as f:
            result = subprocess.run(cmd, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        require(result.returncode == 0, f"failed {test}, see {log}")
        check_test(log, test)
    if cpu_only:
        return
    # The harness-free target owns the macOS main thread and launches Studio.
    for theme in THEMES:
        log = out / f"studio-{theme}.log"
        with log.open("wb") as f:
            result = subprocess.run([*cargo, "--test", "metal"], cwd=ROOT, timeout=240,
                                    env={**env, "PENSIEVE_METAL": "handoff",
                                         "PENSIEVE_THEME_126": theme},
                                    stdout=f, stderr=subprocess.STDOUT)
        require(result.returncode == 0, f"failed Studio handoff, see {log}")


def luminance(rgb):
    def linear(x):
        x /= 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055)**2.4
    return sum(linear(x)*k for x, k in zip(rgb[:3], (0.2126, 0.7152, 0.0722), strict=True))


def contrast(pixels, panel):
    # egui-wgpu returns premultiplied gamma-space RGBA. Compare the modal
    # background with the 99th percentile of contrast, not an isolated outlier.
    counts = Counter(pixels)
    bg = counts.most_common(1)[0][0]

    def ratio(a, b):
        lo, hi = sorted((luminance(a), luminance(b)))
        return (hi+0.05)/(lo+0.05)

    def over(pixel):
        return [min(255, x + panel * (1-pixel[3]/255)) for x in pixel[:3]]

    target = math.ceil(0.99 * counts.total())
    for fg, count in sorted(counts.items(), key=lambda pair: ratio(pair[0], bg)):
        target -= count
        if target <= 0:
            return bg, fg, ratio(fg, bg), ratio(over(fg), over(bg))


def check_labels(lines):
    def rectangle(prefix):
        line, = [s for s in lines if s.startswith(prefix)]
        left, top, right, bottom = map(float, line.removeprefix(prefix).split())
        require(all(math.isfinite(v) for v in (left, top, right, bottom)) and
                left < right and top < bottom, "invalid overview bounds")
        return left, top, right, bottom

    x0, y0, x1, y1 = rectangle("map ")
    boxes = []
    for name in ["42", "7", "99", "33"]:
        x, y, r, b = rectangle(f"label {name} ")
        require(x0 <= x and y0 <= y and r <= x1 and b <= y1, f"clipped label {name}")
        require(all(r < l or x > right or b < t or y > bottom
                    for l, t, right, bottom in boxes), f"overlapping label {name}")
        boxes.append((x, y, r, b))


def check_window(out, theme, panel):
    lines = (out / f"studio-{theme}.log").read_text().splitlines()
    expected = [f"handoff step={i} viewport={str(i in (0, 6, 15, 22)).lower()} "
                f"receipt={str(i in (14, 21)).lower()}" for i in range(23)]
    require([s for s in lines if s.startswith("handoff ")] == expected and
            lines.count("PASS Studio handoff") == 1, "missing Studio window replay")
    require([s for s in lines if s.startswith("native ")] == [
        "native Received review 1 · synthetic-122 · 4 images · no training",
        "native Received review 1 · synthetic-v1 · 3 images · no training",
    ], "wrong native handoff receipts")
    check_labels(lines)
    require(lines.count("overview disjoint_visible=true residual=true") == 1,
            "missing residual or clipped/overlapping camera labels")
    for name in ["training", "mask", "camera", "receipt", "frontend"]:
        row, = [s.split() for s in lines if s.startswith(f"crop {name} ")]
        raw = (out / f"{theme}-{name}.rgba").read_bytes()
        width, height = map(int, row[2:4])
        w, h = map(int, row[4].removeprefix("root=").split("x"))
        x, y = (int(s.split("=")[1]) for s in row[6:8])
        require(len(raw) == 4 * width * height and 0 <= x < x + width <= w and
                0 <= y < y + height <= h, "incomplete root crop")
        bg, fg, direct, blended = contrast(zip(*[iter(raw)]*4, strict=True), panel)
        print(f"{theme} {name} bg={bg} fg={fg} RGB={direct:.3f} composite={blended:.3f}")
        require(all(abs(c-panel) <= 2 for c in bg[:3]) and min(raw[3::4]) == 255 and
                min(direct, blended) >= 4.5, f"poor contrast: {theme} {name}")


def check_test(log, test):
    text = log.read_text()
    require(text.count(f"test {test} ... ") == 1 and
            text.count("test result: ok. 1 passed; 0 failed; 0 ignored;") == 1 and
            "test result: FAILED" not in text, f"missing or failed {test}, see {log}")


def check_probes(out, cpu_only):
    for name, test in TESTS.items():
        check_test(out / (name + ".log"), test)
    identity = (out / "identity.log").read_text()
    require("foreign confirmation=Err(Stale) delivery=Err(Stale) received=0" in identity,
            "missing cross-instance refusal")
    ui = (out / "ui.log").read_text()
    require(ui.count("paint sparse=") == 1 and ui.count("clicked Send to local receiver") == 3
            and ui.count("synthetic-125/loopmap-infer-1.0.0/steps-8 · 3 images") == 1,
            "missing paint or panel replay")
    if not cpu_only:
        for theme, panel in THEMES.items():
            check_window(out, theme, panel)


def references(out):
    raw = (ROOT / "crates/pensieve-reconstruction/src/fixture.json").read_bytes()
    front = {p.name: p.read_bytes() for p in (out / "frontend").iterdir()}
    require(front["fixture.json"] == raw and fingerprint(front) ==
            "d36b86a83d23380ebac24038bdedf56619e97595902a117cd8fd6229a869cc13",
            "wrong #118 manifest or rasters")
    for name, files in fixtures():
        require({str(p.relative_to(out / name)): p.read_bytes()
                 for p in (out / name).rglob("*") if p.is_file()} == files,
                f"changed {name} inputs")
    direct = expected(BIG, "masked")
    control = expected(BIG, "masked")
    control["points"][1]["observations"].append(dict(image_id=7, keypoint_index=0))
    models = [json.loads(raw), direct, control]
    hashes = [fingerprint(front), fingerprint(tables(False)), fingerprint(tables(True))]
    return [dict(id=dict(route="ReviewedFrontend" if i == 1 else "Existing", generation=i,
                         sha256=hashes[i - 1]), model=m) for i, m in enumerate(models, 1)]


def events(refs):
    rows = []

    def event(action, active, confirmed=False):
        rows.append(dict(case=case, action=action, requested=request, active=active,
                         confirmed=confirmed, received=count))

    count = 0
    for case, ref in zip(["frontend", "masked", "outlier"], refs, strict=True):
        request = ref["id"]
        event("inspect", request)
        event("Unconfirmed", request)
        event("confirm", request, True)
        count += 1
        event("deliver", None)
        event("Stale", None)
    generation = count
    for case in ["back", "cancel", "switch", "reload", "expired", "process",
                 "bad-mask", "bad-map", "edited", "no-permission", "training"]:
        generation += 1
        request = dict(refs[0]["id"], generation=generation)
        event("confirm", request, True)
        if case in ("switch", "reload"):
            generation += 1
            event(case, dict(refs[int(case == "switch")]["id"], generation=generation))
        elif case in ("back", "cancel", "process", "bad-mask", "bad-map"):
            event(case, None)
        else:
            event(case, request, True)
        event("Denied" if case in ("no-permission", "training") else "Stale", None)
    return rows


def pose(frame):
    q = frame["rotation_wxyz"]
    w, x, y, z = (v / math.hypot(*q) for v in q)
    # Independent Hamilton rotation matrix. Rows also express the local
    # right/down/forward axes in world coordinates.
    r = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
         [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
         [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    t = frame["translation"]
    center = [-sum(a*b for a, b in zip(col, t, strict=True)) for col in zip(*r)]
    return r, t, center


def project(k, r, t, xyz):
    a, b, c = [d + sum(x*y for x, y in zip(row, xyz, strict=True))
               for row, d in zip(r, t, strict=True)]
    require(c > 0, "behind camera")
    x, y = a / c, b / c
    p = k["parameters"]
    if k["model"] == "SIMPLE_PINHOLE":
        p = [p[0], *p]
    fx, fy, cx, cy, *dist = p
    if dist:
        k1, k2, p1, p2 = dist
        radius = x*x + y*y
        scale = 1 + k1*radius + k2*radius**2
        x, y = (x*scale + 2*p1*x*y + p2*(radius+2*x*x),
                y*scale + 2*p2*x*y + p1*(radius+2*y*y))
    return fx*x + cx, fy*y + cy


HEADER = "generation route sha256 image camera center axes rgb_sha256 point index x y u v residual warning".split()


def geometry(refs):
    for ref in refs:
        m, version = ref["model"], ref["id"]
        for im in m["images"]:
            i = im["id"]
            f, = [f for f in m["frames"] if f["image_id"] == i]
            k, = [c["calibration"] for c in m["cameras"] if c["id"] == f["camera_id"]]
            r, t, center = pose(f["world_to_camera"])
            rgb = b"".join(bytes([0 if version["generation"] == 1 else y+1]) * (k["width"]*3)
                           for y in range(k["height"]))
            if version["route"] == "LoopMapFixture":
                rgb = bytes(PHOTOS[Path(im["original"]["path"]).name][1]) * (k["width"]*k["height"])
            prefix = [str(version["generation"]), version["route"], version["sha256"],
                      str(i), str(f["camera_id"]), center, r, hashlib.sha256(rgb).hexdigest()]
            found = False
            for point in m["points"]:
                for obs in point["observations"]:
                    if obs["image_id"] != i:
                        continue
                    found = True
                    j = obs["keypoint_index"]
                    x, y = im["keypoints"][j]
                    u, v = project(k, r, t, point["xyz"])
                    error = math.hypot(x-u, y-v)
                    yield prefix + [str(point["id"]), str(j), x, y, u, v, error, str(error > 2).lower()]
            if not found:
                yield prefix + [""]*7 + ["true"]


def compare_number(a, b):
    if isinstance(b, list):
        require(isinstance(a, list) and len(a) == len(b), "wrong vector shape")
        for x, y in zip(a, b, strict=True):
            compare_number(x, y)
    else:
        require(type(a) in (float, int) and math.isfinite(a) and abs(a-b) <= 1e-12,
                f"geometry differs: {a} vs {b}")


def verify(files, refs):
    def parse(raw):
        return json.loads(raw, object_pairs_hook=strict_object)

    def exact(actual, expected):
        def encode(obj):
            return json.dumps(obj, sort_keys=True, allow_nan=False)
        require(encode(actual) == encode(expected), "wrong trace, receipt or diagnostics")

    exact([parse(s) for s in files["wizard.jsonl"].splitlines()], events(refs))
    exact(parse(files["handoff.json"]), dict(count=3, receipts=refs))
    exact(parse(files["diagnostics.json"]), [
        dict(id=ref["id"], warning_images=warnings)
        for ref, warnings in zip(refs, [[], [33], [7, 33]], strict=True)])
    verify_geometry(files["overlay-reference.csv"], refs)


def verify_geometry(raw, refs):
    rows = csv.reader(io.StringIO(raw), strict=True)
    require(next(rows, None) == HEADER, "wrong overlay schema")
    for row, want in zip(rows, geometry(refs), strict=True):
        for key, value, item in zip(HEADER, row, want, strict=True):
            if isinstance(item, str):
                require(value == item, f"wrong {key}")
            else:
                compare_number(json.loads(value, object_pairs_hook=strict_object), item)


NAMES = ("wizard.jsonl", "overlay-reference.csv", "diagnostics.json", "handoff.json")


def loopmap_reference(direct):
    digest = fingerprint(dict(fixtures())["loopmap"])
    require(digest == "78f0f52662ae8fc170b9ef0111e0909953f66a3ee8a5622ebfcb91cfc9c45a1e",
            "unreviewed synthetic LoopMap scene")
    trace = []

    def identity(n):
        if n in (6, 8):
            return dict(direct["id"], generation=n)
        return dict(route="LoopMapFixture", generation=n, sha256=digest)

    def event(case, action, request, active=None, confirmed=False, received=0):
        trace.append(dict(case=case, action=action, requested=identity(request),
                          active=identity(active) if active else None,
                          confirmed=confirmed, received=received))

    for n, case in enumerate(["no-permission", "training"], 1):
        event(case, "confirm", n, n, True)
        event(case, "Denied", n)
    for n, name in enumerate(["samples.json", "images/10.png"], 3):
        event(name, "Stale", n)
        event(name, "Unreviewed", n)
    event("switch", "replace", 5, 6)
    event("switch", "Stale", 5)
    for received, case in enumerate(["loopmap", "outlier"]):
        n = 7 + received
        event(case, "inspect", n, n, received=received)
        event(case, "Unconfirmed", n, n, received=received)
        event(case, "confirm", n, n, True, received)
        event(case, "deliver", n, received=received+1)
        event(case, "Stale", n, received=received+1)
    refs = [dict(id=identity(7), model=expected_loopmap(1.0)), dict(direct, id=identity(8))]
    return trace, refs


def verify_loopmap(out, direct):
    folder = out / "loopmap-handoff"
    files = {name: (folder / name).read_text() for name in NAMES}
    trace, refs = loopmap_reference(direct)
    diagnostics = [dict(id=ref["id"], warning_images=warnings)
                   for ref, warnings in zip(refs, [[], [7, 33]], strict=True)]

    def check(data):
        def parse(raw):
            return json.loads(raw, object_pairs_hook=strict_object)
        compare_model([parse(row) for row in data["wizard.jsonl"].splitlines()], trace)
        compare_model(parse(data["handoff.json"]), dict(count=2, receipts=refs))
        compare_model(parse(data["diagnostics.json"]), diagnostics)
        verify_geometry(data["overlay-reference.csv"], refs)

    check(files)
    for name, old, new in [
        ("wizard.jsonl", '"confirmed":true', '"confirmed":false'),
        ("wizard.jsonl", '"action":"Denied"', '"action":"deliver"'),
        ("wizard.jsonl", '"action":"Stale"', '"action":"confirm"'),
        ("handoff.json", '"count":2', '"count":3'),
        ("handoff.json", 'LoopMapFixture', 'Existing'),
        ("handoff.json", 'synthetic-125/', 'personal/'),
        ("handoff.json", '"generation":7', '"generation":6'),
        ("overlay-reference.csv", ',LoopMapFixture,', ',Existing,'),
        ("diagnostics.json", '[7,33]', '[33]'),
    ]:
        require(old in files[name], f"missing control: {old}")
        try:
            check(dict(files, **{name: files[name].replace(old, new, 1)}))
        except ValueError:
            continue
        raise ValueError(f"accepted altered LoopMap record: {old}")
    print("LoopMap + existing: 20 events, 2 single-use receipts, 9 rejected mutations")


def controls(files, refs):
    wizard, overlay, diagnostic, handoff = NAMES
    rejected = []

    def reject(name, label, raw):
        try:
            verify(dict(files, **{name: raw}), refs)
        except (ValueError, csv.Error):
            rejected.append(name + " " + label)
        else:
            raise ValueError(f"accepted forged {name} {label}")

    for name, data in files.items():
        reject(name, "short", data[:len(data)//2])
        reject(name, "extra", data + data)
        reject(name, "empty", "")
    for name, keys, value in [
        (handoff, ["count"], 4), (handoff, ["receipts", 1, "id", "generation"], True),
        (handoff, ["receipts", 0, "model", "source_version"], "real"),
        (handoff, ["receipts", 2, "model", "cameras", 0, "calibration", "parameters", 5], 0),
        (handoff, ["receipts", 0, "model", "frames", 0, "world_to_camera", "translation", 0], 0),
        (handoff, ["receipts", 1, "model", "images", 1, "mask"], None),
        (handoff, ["receipts", 1, "model", "points", 0, "observations", 2, "image_id"], 7),
        (diagnostic, [2, "warning_images"], [33]), (diagnostic, [1, "id", "route"], "real")
    ]:
        obj = target = json.loads(files[name])
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        reject(name, str(keys), json.dumps(obj))
    reject(handoff, "duplicate field", '{"count":3,' + files[handoff][1:])
    trace = files[wizard].splitlines()
    for i in range(len(trace)):
        reject(wizard, f"missing event {i}", "\n".join(trace[:i] + trace[i+1:]))
    for field, value in [("confirmed", False), ("active", None), ("received", 1), ("action", "deliver")]:
        event = json.loads(trace[2])
        event[field] = value
        reject(wizard, field, "\n".join(trace[:2] + [json.dumps(event)] + trace[3:]))
    rows = list(csv.reader(io.StringIO(files[overlay])))
    for j, key in enumerate(HEADER):
        stream = io.StringIO()
        new = rows[1].copy()
        new[j] = "true" if key == "warning" else "123456"
        csv.writer(stream).writerows([rows[0], new, *rows[2:]])
        reject(overlay, key, stream.getvalue())
    for invalid in ["NaN", "Infinity", "true", "1e1000"]:
        reject(overlay, "bad residual " + invalid, files[overlay].replace(",0,false", f",{invalid},false", 1))
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true", help="partial run without Studio or GPU")
    mode.add_argument("--verify", type=Path, help="read-only replay of saved captures")
    mode.add_argument("--verify-cpu", type=Path, help="read-only replay without native window evidence")
    parser.add_argument("--release", action="store_true", help="use optimized tests for a fresh capture")
    args = parser.parse_args()
    out = args.verify or args.verify_cpu
    if out is not None and args.release:
        parser.error("--release requires a fresh capture")
    cpu_only = args.cpu_only or args.verify_cpu is not None
    if out is None:
        root = ROOT / "target/126/R4"
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=root, prefix="handoff-"))
        print(out, flush=True)
        capture(out, cpu_only, args.release)
    check_probes(out, cpu_only)
    refs = references(out)
    verify_loopmap(out, refs[2])
    files = {name: (out / name).read_text() for name in NAMES}
    verify(files, refs)
    negative = controls(files, refs)
    require(len(negative) == 94, "incomplete negative controls")
    rejected = "\n".join(negative) + "\n"
    if args.verify is None and args.verify_cpu is None:
        (out / "rejected.txt").write_text(rejected)
    require((out / "rejected.txt").read_text() == rejected, "changed rejection list")
    if cpu_only:
        print(f"CPU ONLY: {len(events(refs))} events, 3 single-use local receipts, "
              f"{len(negative)} rejected mutations, no Studio window")
        return
    print(f"OK: {len(events(refs))} events, 11 images, 16 observations, "
          f"3 single-use local receipts, {len(negative)} rejected mutations")
    print(out)


if __name__ == "__main__":
    main()
