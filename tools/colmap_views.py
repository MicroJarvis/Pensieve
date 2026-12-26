"""Project-authored, fixed pinhole views. Standard library only, no source photos."""
from hashlib import sha256, shake_256
import struct
import zlib

WIDTH, HEIGHT = 800, 600
NAMES = tuple(f"view {i:02}.png" for i in range(8))


def png(rows):
    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload)))

    # Stored deflate blocks make the exact file identities independent of zlib.
    raw = b"".join(b"\0" + row for row in rows)
    parts = [b"\x78\x01"]
    for i in range(0, len(raw), 65535):
        block = raw[i:i+65535]
        n = len(block)
        parts.extend((struct.pack("<BHH", i+n == len(raw), n, n ^ 65535), block))
    parts.append(struct.pack(">I", zlib.adler32(raw)))
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", b"".join(parts)) + chunk(b"IEND", b""))


def texture(layer):
    # Independent multiscale albedo for each plane.
    fields = [(s, shake_256(bytes([layer, s])).digest((1080//s+1)*(680//s+1)))
              for s in (4, 9, 19)]
    for y in range(680):
        a, b, c = (data[(y//s)*(1080//s+1):][:1080//s+1] for s, data in fields)
        yield bytes((2*a[x//4]+b[x//9]+c[x//19])//4 for x in range(1080))


def views():
    # Frontoparallel textured panels in front of a continuous background.
    # f=720, depths 720/d. For center (i,j,0) each panel shifts (-i*d,-j*d).
    panels = [(10, 0, 0, 1080, 680), (18, 150, 100, 430, 405),
              (27, 585, 250, 892, 597), (36, 405, 406, 602, 635)]
    textures = [list(texture(i)) for i in range(len(panels))]
    for i, name in enumerate(NAMES):
        j = (0, 1, 1, 0, -1, -1, 0, 1)[i]
        rows = [bytearray(WIDTH) for _ in range(HEIGHT)]
        for (d, left, top, right, bottom), tex in zip(panels, textures, strict=True):
            dx, dy = i*d, 40+j*d
            start, end = max(left, dx), min(right, dx+WIDTH)
            for y in range(max(top, dy), min(bottom, dy+HEIGHT)):
                rows[y-dy][start-dx:end-dx] = tex[y][start:end]
        yield name, png(rows)


def generate(root):
    folder = root / "images"
    folder.mkdir(parents=True)
    files = dict(views())
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return {name: sha256(data).hexdigest() for name, data in files.items()}
