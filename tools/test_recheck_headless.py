"""Exercise the #117 verifier with mutations of this run's real captures."""
from io import BytesIO
import json

from PIL import Image
from check_deps import require


def controls(logs, studio, nonce, pid, evidence, raw, png):
    from recheck_headless import canonical, compare, desktop, diagnostic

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
    reject("other frame", compare, 180, raw, png)
    reject("short frame", compare, 0, raw[:-1], png)
    reject("short PNG", compare, 0, raw, png[:-1])
    reject("trailing PNG", compare, 0, raw, png+b"x")

    def encode(image):
        data = BytesIO()
        image.save(data, format="PNG")
        return data.getvalue()

    with Image.open(BytesIO(png)) as image:
        reject("wrong dimensions", compare, 0, raw, encode(image.crop((0, 0, 536, 295))))
        reject("wrong channels", compare, 0, raw, encode(image.convert("RGBA")))
        for channel in range(3):
            for delta in (2, 3):
                pixel = [0, 0, 0]
                pixel[channel] = delta
                image.putpixel((536, 294), tuple(pixel))
                if delta == 2:
                    require(compare(0, raw, encode(image))[channel] == 2, "tolerance edge rejected")
                else:
                    reject(f"last pixel channel {channel}", compare, 0, raw, encode(image))
    (logs / "controls.log").write_text("\n".join(rejected) + "\n")
    print(f"PASS {len(rejected)} negative mutations and 3 tolerance boundary controls")
