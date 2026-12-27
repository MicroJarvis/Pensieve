#!/usr/bin/env python3
"""Decode bundled SOG independently via zipfile and Pillow. See docs/sog.md."""
from __future__ import annotations

import argparse
import io
import json
import math
import struct
import warnings
import zipfile
from pathlib import Path

from PIL import Image

FIXTURES = Path(__file__).resolve().parents[1] / "crates/pensieve-io/tests/fixtures/sog"
MAX_COUNT = 16_777_216
LIMITS = {
    2: dict(rotation_deg=1.2, scale=0.5, ac=0.5, dc_coeff=0.5, dc_linear=0.02, alpha=1/255),
    3: dict(rotation_deg=1.2, scale=0.5, ac=0.5, dc_coeff=0.5, dc_linear=0.02, alpha=0.012),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def webp(name, data):
    check(data[:4] == b"RIFF" and data[8:12] == b"WEBP", f"{name} header")
    check(struct.unpack_from("<I", data, 4)[0] + 8 == len(data), f"{name} size")
    offset, lossless = 12, False
    while offset < len(data):
        check(offset + 8 <= len(data), f"{name} short chunk header")
        tag, size = struct.unpack_from("<4sI", data, offset)
        offset += 8 + size
        check(offset <= len(data), f"{name} short payload")
        if size % 2:
            check(data[offset:offset+1] == b"\0", f"{name} missing padding")
            offset += 1
        check(tag != b"VP8 ", f"{name} lossy")
        lossless |= tag == b"VP8L"
    check(lossless, f"{name} missing VP8L")
    with Image.open(io.BytesIO(data)) as image:
        check(max(image.size) <= 16384, f"{name} dimensions")
        return image.convert("RGBA")


def quaternion(version, pixel):
    if version == 2:
        index = pixel[3] - 252
        check(0 <= index <= 3, "bad quaternion mode")
        q = [(v / 255 - 0.5) * math.sqrt(2) for v in pixel[:3]]
        q.insert(index, math.sqrt(max(0, 1 - sum(x*x for x in q))))
        return q
    p = [(v - 128) / 127 for v in pixel[:3]]
    radius = math.hypot(*p)
    angle = math.pi / 2 * radius
    scale = math.sin(angle) / radius if radius else 0
    return [math.cos(angle), *(v * scale for v in p)]


def decode(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        check(len(names) == len(set(names)), "duplicate ZIP entry")
        check(all("/" not in n and "\\" not in n for n in names), "unsafe entry")
        meta = json.loads(archive.read("meta.json"))
        version, count = meta["version"], meta["count"]
        check(version in LIMITS, "unsupported version")
        check(type(count) is int and 0 < count <= MAX_COUNT, "invalid count")
        check(meta.get("blind") is None, "blind data")
        means = meta["means"]
        lo, hi = means["mins"], means["maxs"]
        bound = math.log1p(1e6)
        check(len(lo) == len(hi) == 3 and all(-bound <= a <= b <= bound
              for a, b in zip(lo, hi)), "invalid position range")
        shn = meta.get("shN")
        fields = ["means", "scales", "quats", "sh0"]
        if shn:
            fields.append("shN")
            check(1 <= shn["bands"] <= version + 1, "bad SH bands")
            check(1 <= shn["count"] <= 256**version, "bad SH palette")
        refs = [n for key in fields for n in meta[key]["files"]]
        check(len(refs) == len(set(refs)), "duplicate reference")
        check(all(n in names for n in refs), "missing file")
        for key in ("scales", "sh0", "shN"):
            if key in meta:
                cb = meta[key]["codebook"]
                limit = 20 if key == "scales" else 64
                check(len(cb) == 256 and all(abs(x) <= limit for x in cb), f"bad {key}")
        images = [webp(n, archive.read(n)) for n in refs]

    low, high, scales, quats, dc, *other = images
    width, height = low.size
    check(count <= width * height, "count exceeds capacity")
    check(all(im.size == low.size for im in images[:5]), "dimension mismatch")
    coeffs = 0
    if shn:
        centroids, labels = other
        coeffs = (shn["bands"] + 1)**2 - 1
        check(labels.size == low.size, "label dimensions")
        check(centroids.size == (64 * coeffs, (shn["count"] + 63)//64), "palette dimensions")

    def rows():
        for i in range(count):
            xy = i % width, i // width
            xyz = []
            for a, b, lower, upper in zip(lo, hi, low.getpixel(xy), high.getpixel(xy)):
                t = a + (b-a) * (lower + 256*upper) / 65535
                xyz.append(math.copysign(math.expm1(abs(t)), t))
            q = quaternion(version, quats.getpixel(xy))
            scale = [meta["scales"]["codebook"][v] for v in scales.getpixel(xy)[:3]]
            rgb = dc.getpixel(xy)
            sh = [meta["sh0"]["codebook"][v] for v in rgb[:3]]
            alpha = rgb[3] / 255 if version == 2 else (rgb[3] / 204)**2
            if shn:
                label = int.from_bytes(bytes(labels.getpixel(xy)[:version]), "little")
                check(label < shn["count"], "invalid label")
                for j in range(coeffs):
                    pixel = centroids.getpixel(((label % 64)*coeffs + j, label//64))
                    sh.extend(shn["codebook"][v] for v in pixel[:3])
            yield xyz, q, scale, sh, alpha

    return meta, low.size, rows()


def linear_dc(coefficient):
    srgb = 0.5 + coefficient / math.sqrt(4 * math.pi)
    return srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055)**2.4


def verify(path, reference=None):
    meta, size, rows = decode(path)
    version, count = meta["version"], meta["count"]
    report = dict(file=path.name, version=version, count=count, dimensions=size)
    if not reference:
        check(sum(1 for _ in rows) == count, "row count mismatch")
        return report
    if path.name.startswith("upstream-"):
        expected, k = 128, 16
    elif path.name.startswith("playcanvas-"):
        expected, k = 257, 4
    else:
        expected, k = 261, {2: 16, 3: 25}[version]
    check(count == expected, "reference count mismatch")
    check(path.stem.endswith(f"v{version}"), "reference version mismatch")
    data = json.loads(reference.read_text())
    transforms, coefficients, logits = (data[k] for k in ("transforms", "sh", "logits"))
    stride = 3 * k
    check((len(transforms), len(coefficients), len(logits)) == (10*count, stride*count, count),
          "reference shape mismatch")
    limits = LIMITS[version].copy()
    means = meta["means"]
    for axis, a, b in zip("xyz", means["mins"], means["maxs"]):
        limits[axis] = math.exp(max(abs(a), abs(b))) * math.expm1((b-a)/65535) + 1e-5
    maxima = dict.fromkeys(limits, 0.0)
    for i, (xyz, q, scale, sh, alpha) in enumerate(rows):
        t = transforms[i*10:(i+1)*10]
        reference_sh = coefficients[i*stride:(i+1)*stride]
        check(len(sh) == stride, "SH coefficient count")
        cosine = abs(sum(x*y for x, y in zip(t[3:7], q))) / (math.hypot(*t[3:7])*math.hypot(*q))
        errors = dict(zip("xyz", (abs(x-y) for x, y in zip(t, xyz))))
        errors["rotation_deg"] = 2*math.degrees(math.acos(min(1, cosine)))
        errors["scale"] = max(abs(x-y) for x, y in zip(t[7:], scale))
        if i == 0:
            report.update(host_dc=reference_sh[:3], wire_dc=sh[:3])
            if expected in (128, 261):
                first = [-0.875, -0.625, -0.375] if expected == 128 else [0.35, 0.47, 0.59]
                check(max(abs(x-y) for x, y in zip(reference_sh, first)) < 1e-6, "first DC")
        diffs = [abs(x-y) for x, y in zip(reference_sh, sh)]
        errors["dc_coeff"], errors["ac"] = max(diffs[:3]), max(diffs[3:])
        errors["dc_linear"] = max(abs(linear_dc(x)-linear_dc(y))
                                  for x, y in zip(reference_sh[:3], sh[:3]))
        errors["alpha"] = abs(alpha - 1/(1+math.exp(-logits[i])))
        for name, value in errors.items():
            check(value <= limits[name], f"{path.name} row {i} {name} {value} > {limits[name]}")
            maxima[name] = max(maxima[name], value)
    report.update(max_errors=maxima, limits=limits)
    return report


def negatives(folder):
    """Use externally encoded data so malformed-input tests don't depend on our writer."""
    folder.mkdir()
    with zipfile.ZipFile(FIXTURES / "playcanvas-v2.sog") as archive:
        base = {n: archive.read(n) for n in archive.namelist()}

    def package(name, changes, duplicate=None):
        with zipfile.ZipFile(folder / f"{name}.sog", "w", zipfile.ZIP_DEFLATED) as z:
            for key, data in (base | changes).items():
                if data is not None:
                    z.writestr(key, data)
            if duplicate:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "Duplicate name")
                    z.writestr(duplicate, base[duplicate])

    for name, keys, value in [
        ("version", ["version"], 99), ("count", ["count"], MAX_COUNT + 1),
        ("capacity", ["count"], 9999), ("zero", ["count"], 0), ("blind", ["blind"], []),
        ("bad-path", ["means","files",0], "../evil.webp"), ("bands", ["shN","bands"], 5),
        ("range", ["means","maxs",0], -10), ("bounds", ["means","maxs",0], 1e9),
        ("nonfinite", ["sh0","codebook",0], math.nan), ("scale", ["scales","codebook",255], 21),
        ("sh", ["shN","codebook",255], 65), ("short-codebook", ["sh0","codebook"], [0]),
    ]:
        meta = json.loads(base["meta.json"])
        obj = meta
        for key in keys[:-1]:
            obj = obj[key]
        obj[keys[-1]] = value
        package(name, {"meta.json": json.dumps(meta)})
    package("missing", {"sh0.webp": None})
    package("duplicate-meta", {}, "meta.json")
    package("duplicate-texture", {}, "quats.webp")
    package("truncated-webp", {"sh0.webp": base["sh0.webp"][:-1]})
    package("bad-header", {"sh0.webp": b"BAD!" + base["sh0.webp"][4:]})
    for name, tail in [("orphan", b"x"), ("missing-pad", b"JUNK\x01\0\0\0x"),
                       ("short-chunk", b"JUNK\x04\0\0\0xy")]:
        raw = bytearray(base["sh0.webp"] + tail)
        struct.pack_into("<I", raw, 4, len(raw)-8)
        package(name, {"sh0.webp": raw})
    for name, key, pixel in [("quat", "quats.webp", (128,128,128,1)),
                             ("label", "shN_labels.webp", (255,255,255,255)),
                             ("lossy", "sh0.webp", None)]:
        image = webp(key, base[key])
        if pixel:
            image.putpixel((0,0), pixel)
        buf = io.BytesIO()
        image.save(buf, format="WEBP", lossless=bool(pixel))
        package(name, {key: buf.getvalue()})
    (folder / "truncated.sog").write_bytes((FIXTURES / "playcanvas-v2.sog").read_bytes()[:-1])
    for path in sorted(folder.glob("*.sog")):
        try:
            verify(path)
        except (ValueError, zipfile.BadZipFile) as exc:
            print(json.dumps(dict(rejected=path.name, reason=str(exc))))
        else:
            raise ValueError(f"negative accepted: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--prepare", type=Path, help="create negative fixtures in a fresh run directory")
    parser.add_argument("--verify", type=Path, help="compare Rust test outputs to independent decoding")
    args = parser.parse_args()
    if args.prepare:
        negatives(args.prepare / "negative")
    if args.verify:
        for version in (2, 3):
            for root, stem in [(args.verify, f"v{version}"), (FIXTURES, f"upstream-v{version}"),
                               (FIXTURES, f"playcanvas-v{version}")]:
                print(json.dumps(verify(root / f"{stem}.sog", args.verify / f"{stem}.json")))
        args.files.append(FIXTURES / "external-toy-cat.sog")
    if not args.prepare and not args.files:
        parser.error("specify files, --prepare or --verify")
    for path in args.files:
        print(json.dumps(verify(path)))


if __name__ == "__main__":
    main()
