"""Exercise the #117 verifier with mutations of this run's real captures."""
from io import BytesIO
import json
import re
from zlib import compress, crc32

from PIL import Image
from check_deps import require


def chunk(kind, data):
    return len(data).to_bytes(4) + kind + data + crc32(kind + data).to_bytes(4)


def stream_controls(yaw, frame, png, reject):
    from recheck_headless import SIZE, check_png, compare

    # Rebuild valid chunk envelopes so a CRC failure can't mask a stream defect.
    header = png[16:29]
    parts = []
    pos = 33
    while pos < len(png):
        end = pos + 8 + int.from_bytes(png[pos:pos+4])
        if png[pos+4:pos+8] == b"IDAT":
            parts.append(png[pos+8:end])
        pos = end + 4
    data = b"".join(parts)

    def rebuild(*streams, ihdr=header):
        return (png[:8] + chunk(b"IHDR", ihdr)
                + b"".join(chunk(b"IDAT", part) for part in streams) + png[-12:])

    # Split the zlib header and Adler-32 across chunks, including an empty IDAT.
    split = rebuild(data[:1], data[1:-3], b"", data[-3:])
    require(compare(yaw, frame, split) == compare(yaw, frame, png), "split IDAT changed pixels")
    for field, index in (("width", 3), ("height", 7), ("depth", 8), ("color", 9),
                         ("compression", 10), ("filter", 11), ("interlace", 12)):
        changed = bytearray(header)
        changed[index] ^= 1
        reject(f"{yaw}.png IHDR {field}", check_png, rebuild(data, ihdr=bytes(changed)))

    with Image.open(BytesIO(png)) as image:
        rgb = image.tobytes()
    wide = bytearray(2 * len(rgb))
    wide[::2] = wide[1::2] = rgb
    width = SIZE[0] * 6
    rows16 = b"".join(b"\0" + wide[i:i+width] for i in range(0, len(wide), width))
    rgb16 = rebuild(compress(rows16), ihdr=header[:8] + b"\x10" + header[9:])
    budget = (1 + 3 * SIZE[0]) * SIZE[1]
    gap = chunk(b"tEXt", b"label\0gap")
    for name, changed in [
        ("RGB16", rgb16),
        ("truncated Adler", rebuild(data[:-1])),
        ("wrong Adler", rebuild(data[:-1] + bytes([data[-1] ^ 1]))),
        ("trailing bytes", rebuild(data + b"one")),
        ("second stream", rebuild(data + compress(b""))),
        ("second stream in next IDAT", rebuild(data, compress(b""))),
        ("interrupted IDAT", png[:33] + chunk(b"IDAT", data[:1]) + gap
         + chunk(b"IDAT", data[1:]) + png[-12:]),
        ("short scanlines", rebuild(compress(bytes(budget - 1)))),
        ("excess scanlines", rebuild(compress(bytes(budget + 1)))),
        ("invalid row filter", rebuild(compress(b"\x05" + bytes(budget - 1)))),
    ]:
        reject(f"{yaw}.png {name}", check_png, changed)


def png_mutations(png):
    require(png[-12:] == bytes.fromhex("0000000049454e44ae426082"), "missing IEND mutation site")
    yield "IEND length=1", png[:-9] + b"\x01" + png[-8:]
    yield "missing IEND", png[:-12]
    yield "duplicate IEND", png + png[-12:]
    extra = b"IENDx"
    yield "nonempty IEND valid CRC", png[:-12] + (1).to_bytes(4) + extra + crc32(extra).to_bytes(4)
    yield "short PNG", png[:-1]
    yield "trailing PNG", png + b"x"
    pos = 8
    while pos < len(png):
        kind = png[pos+4:pos+8].decode("ascii")
        end = pos + 12 + int.from_bytes(png[pos:pos+4])
        yield f"{kind} CRC", png[:end-1] + bytes([png[end-1] ^ 1]) + png[end:]
        yield f"{kind} oversized", png[:pos] + b"\xff" * 4 + png[pos+4:]
        pos = end


def controls(logs, studio, nonce, pid, evidence):
    from recheck_headless import canonical, check_upload, compare, desktop, diagnostic

    rejected = []

    def reject(name, function, *args):
        try:
            function(*args)
        except (ValueError, OSError, SyntaxError) as exc:
            rejected.append(f"{name} rejected {exc}")
        else:
            raise ValueError(f"accepted mutation {name}")

    rows, trace, status = studio
    for name, changed in [
        ("no frames", ""), ("truncated", rows[:-1]), ("duplicate", rows + rows),
        ("nonce", rows.replace(nonce, "old")), ("pid", rows.replace(f",{pid}]", ",0]", 1)),
        ("points", rows.replace(",295,5]", ",295,4]")), ("angle", rows.replace("180", "90")),
    ]:
        require(changed != rows, "Studio mutation site missing")
        reject(name, desktop, changed, trace, status, nonce, pid)
    reject("Studio exit", desktop, rows, trace, 1, nonce, pid)
    reject("trace truncation", desktop, rows, trace[:-1], status, nonce, pid)
    reject("fabricated trace", desktop, rows, "backend: Metal\nPASS viewport reference\n", status, nonce, pid)
    reject("sample", desktop, rows, trace.replace("slot=1 frame=5", "slot=0 frame=5"), status, nonce, pid)
    reject("analytic tolerance", desktop, rows, trace.replace("tolerance=2", "tolerance=3"), status, nonce, pid)

    for name, (text, log, code, args, error) in evidence.items():
        reject(name + " exit", diagnostic, text, log, 1-code, args, error)
        reject(name + " truncated", diagnostic, text[:-1], log, code, args, error)
    cameras = {k: v for k, v in evidence.items() if k.startswith("camera-")}
    for name, (text, log, code, args, error) in cameras.items():
        for other, (replacement, *_) in cameras.items():
            if name != other:
                reject(f"{name} with {other}", diagnostic, replacement, log, code, args, error)
        obj = json.loads(text)
        obj["message"] += "x"
        reject(name + " suffix", diagnostic, canonical(obj), log, code, args, error)

    for source, upload in (("Studio", trace), ("CLI", evidence["render-180"][1])):
        fields = [line for line in upload.splitlines() if line.startswith("model field=")]
        reject(source + " reordered", check_upload, "\n".join(reversed(fields)))
        reject(source + " missing field", check_upload, "\n".join(fields[:2]))
        reject(source + " duplicate field", check_upload, "\n".join(fields + fields[:1]))
        for i, line in enumerate(fields):
            start, length, capacity = map(int, re.search(
                r"offset=(\d+) bytes=(\d+) .*size: (\d+),", line).groups())
            edge = capacity - length
            label = f"{source} field {i}"
            for offset in (edge, edge + 1, 99999999, -1):
                changed = line.replace(f"offset={start} ", f"offset={offset} ")
                sample = upload.replace(line, changed)
                if offset == edge:
                    check_upload(sample)
                else:
                    reject(f"{label} offset={offset}", check_upload, sample)
            for defect, changed in [
                ("undersized", line.replace(f"size: {capacity},", f"size: {length-1},")),
                ("overflow", line.replace(f"size: {capacity},", f"size: {2**64},")),
                ("missing capacity", line.split(", size:")[0]),
                ("trailing", line + " size: 99999999"),
            ]:
                reject(f"{label} {defect}", check_upload, upload.replace(line, changed))
    text, log, code, args, error = evidence["render-0"]
    for name, changed in [
        ("empty", ""), ("fake", '{"status":"ok"}' + "\n"), ("multiple", text+text),
        ("duplicate field", text.replace('"points":5', '"points":2,"points":5')),
        ("trailing", text + "PASS\n"), ("type", text.replace('"asset":1', '"asset":true')),
    ]:
        reject(name, diagnostic, changed, log, code, args, error)
    for key, value in [
        ("points", 4), ("points", 5.0), ("input", "other.ply"), ("bounds", None),
        ("metadata.bytes", 281), ("metadata.sh_count", 4), ("image.width", 536),
        ("image.height", 296), ("image.path", "wrong.png"), ("camera", [180., 0., 0.]),
        ("status", "error"), ("extra", True),
    ]:
        obj = json.loads(text)
        parent, _, field = key.rpartition(".")
        (obj[parent] if parent else obj)[field] = value
        reject(key, diagnostic, canonical(obj), log, code, args, error)
    reject("trace", diagnostic, text, log[:-1], code, args, error)
    reject("missing draw", diagnostic, text, log.replace("visible=true", "visible=false"), code, args, error)
    reject("duplicate draw", diagnostic, text, log + log, code, args, error)
    reject("upload", diagnostic, text, log.replace("bytes=200 ", "bytes=201 "), code, args, error)
    raw = (logs.parent / "studio.0.rgba").read_bytes()
    png = (logs.parent / "0.png").read_bytes()
    other_raw = (logs.parent / "studio.180.rgba").read_bytes()
    other_png = (logs.parent / "180.png").read_bytes()
    reject("other frame", compare, 180, raw, png)
    reject("short frame", compare, 0, raw[:-1], png)

    def encode(image):
        data = BytesIO()
        image.save(data, format="PNG")
        return data.getvalue()

    with Image.open(BytesIO(png)) as image:
        reject("wrong dimensions", compare, 0, raw, encode(image.crop((0, 0, 536, 295))))
        reject("wrong channels", compare, 0, raw, encode(image.convert("RGBA")))
    for yaw, frame, original in ((0, raw, png), (180, other_raw, other_png)):
        stream_controls(yaw, frame, original, reject)
        for defect, changed in png_mutations(original):
            reject(f"{yaw}.png {defect}", compare, yaw, frame, changed)
        with Image.open(BytesIO(original)) as image:
            for channel in range(3):
                for delta in (2, 3):
                    pixel = [0, 0, 0]
                    pixel[channel] = delta
                    image.putpixel((536, 294), tuple(pixel))
                    if delta == 2:
                        require(compare(yaw, frame, encode(image))[channel] == 2, "tolerance edge rejected")
                    else:
                        label = f"last pixel channel {channel}"
                        reject(label if yaw == 0 else f"{yaw}.png {label}", compare, yaw, frame, encode(image))
    (logs / "controls.log").write_text("\n".join(rejected) + "\n")
    return len(rejected)
