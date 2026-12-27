#!/usr/bin/env python3
"""Independent structural and formula checker for a standard bundled SOG."""
from __future__ import annotations
import json, math, struct, sys, zipfile
from pathlib import Path
try:
    from PIL import Image
except Exception as exc:
    raise SystemExit(f"Pillow is required: {exc}")

MAX_COUNT = 16_777_216
MAX_DIM = 16_384
LOSSLESS = {"VP8L"}

def fail(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")

def webp_info(name: str, data: bytes):
    if len(data) < 16 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        fail(f"{name}: invalid RIFF/WEBP")
    if struct.unpack_from("<I", data, 4)[0] + 8 != len(data):
        fail(f"{name}: truncated or trailing bytes")
    p, lossless = 12, False
    while p + 8 <= len(data):
        tag = data[p:p+4].decode("ascii", "replace")
        n = struct.unpack_from("<I", data, p + 4)[0]
        p += 8 + n + (n & 1)
        if p > len(data): fail(f"{name}: truncated chunk")
        if tag == "VP8 ": fail(f"{name}: lossy VP8 is forbidden")
        lossless |= tag == "VP8L"
    if p != len(data) or not lossless: fail(f"{name}: no lossless VP8L payload")
    with Image.open(__import__("io").BytesIO(data)) as img:
        img.load()
        if img.width == 0 or img.height == 0 or img.width > MAX_DIM or img.height > MAX_DIM:
            fail(f"{name}: invalid dimensions")
        return img.convert("RGBA")

def require(meta, key):
    value = meta.get(key)
    if value is None: fail(f"missing metadata field {key}")
    return value

def main(path: str) -> int:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)): fail("duplicate ZIP names")
        if "meta.json" not in names: fail("missing meta.json")
        meta = json.loads(z.read("meta.json"))
        version = require(meta, "version")
        if version not in (2, 3): fail(f"unsupported version {version}")
        count = int(require(meta, "count"))
        if count < 0 or count > MAX_COUNT: fail("count out of range")
        means = require(meta, "means")
        required = list(means["files"]) + list(require(meta, "scales")["files"]) + list(require(meta, "quats")["files"]) + list(require(meta, "sh0")["files"])
        if "shN" in meta:
            required += list(meta["shN"]["files"])
        if len(required) != len(set(required)): fail("duplicate referenced files")
        images = {}
        for name in required:
            if name not in names or "/" in name or name.startswith("."): fail(f"invalid or missing referenced file {name}")
            images[name] = webp_info(name, z.read(name))
        dims = {(img.width, img.height) for img in images.values()}
        if len(dims) < 1: fail("no images")
        width, height = images[means["files"][0]].size
        if any(img.size != (width, height) for img in [images[n] for n in means["files"] + require(meta, "scales")["files"] + require(meta, "quats")["files"] + require(meta, "sh0")["files"]]): fail("base image dimensions disagree")
        if count > width * height: fail("count exceeds image capacity")
        for key in ("scales", "sh0"):
            cb = require(meta, key)["codebook"]
            if len(cb) != 256 or any(not math.isfinite(float(x)) for x in cb): fail(f"bad {key} codebook")
        for x in means["mins"] + means["maxs"]:
            if not math.isfinite(float(x)): fail("non-finite means range")
        if meta.get("blind") is not None: fail("blind data is unsupported by Pensieve")
        if "shN" in meta:
            shn = meta["shN"]
            max_bands = 3 if version == 2 else 4
            if not 1 <= int(shn["bands"]) <= max_bands: fail("invalid SH bands")
            limit = 65536 if version == 2 else 16_777_216
            if not 1 <= int(shn["count"]) <= limit: fail("invalid SH palette count")
            if len(shn["codebook"]) != 256 or any(not math.isfinite(float(x)) for x in shn["codebook"]): fail("bad SH codebook")
        print(json.dumps({"path": str(Path(path).resolve()), "version": version, "count": count, "dimensions": [width, height], "files": required, "status": "ok"}, sort_keys=True))
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2: fail("usage: recheck_sog.py FILE.sog")
    raise SystemExit(main(sys.argv[1]))
