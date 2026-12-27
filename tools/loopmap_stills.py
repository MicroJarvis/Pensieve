"""Fixed, procedural stills for the single-host #125 research control."""
import hashlib
import json
import struct
import zlib

import numpy as np

from check_deps import require


def png(frame):
    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    rows = b"".join(b"\0" + row.tobytes() for row in frame)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 384, 256, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, level=0)) + chunk(b"IEND", b""))


def render(i):
    # Parallel cameras looking at three textured planes. Uniform horizontal
    # camera motion gives three distinct integer disparities per frame.
    y, u = np.indices((256, 384))
    x = u + i * 10
    rng = np.random.default_rng(125)
    canvas = rng.integers(0, 30, (256, 512, 1))
    pigments = rng.integers(35, 212, (12, 18, 3))
    # Staggered masonry and mortar.
    brick = x + 18 * (y // 24 % 2)
    image = pigments[y // 24, brick // 36] + canvas[y, x]
    image[(brick % 36 < 2) | (y % 24 < 2)] = [175, 163, 141]
    layer = np.full_like(x, 10)
    for speed, left, top, width, height, tile in [(15, 112, 40, 224, 168, 28),
                                                   (24, 228, 132, 124, 110, 15)]:
        a, b = u + i * speed - left, y - top
        mask = (a >= 0) & (a < width) & (b >= 0) & (b < height)
        layer[mask] = speed
        edge = np.minimum.reduce([a, b, width-1-a, height-1-b])
        colors = rng.integers(25, 195, (20, 36, 3))
        pattern = colors[(b//tile) % 20, (a//tile) % 36] + canvas[y, u + speed*i]
        rings = (a % tile - tile//2)**2 + (b % tile - tile//2)**2
        pattern[rings < (tile//4)**2] = [243, 231, 173]
        pattern[edge < 7] = [54, 44, 33]
        pattern[edge == 5] = [229, 185, 93]
        image[mask] = pattern[mask]
    return image.astype(np.uint8), layer


def prepare(root):
    frames, layers = zip(*(render(i) for i in range(5)))
    images = root / "images"
    images.mkdir(mode=0o700)
    plan = []
    for i, frame in enumerate(frames):
        path = images / f"{i:03d}.png"
        data = png(frame)
        path.write_bytes(data)
        path.chmod(0o400)
        plan.append([path.name, 384, 256, hashlib.sha256(data).hexdigest()])
    images.chmod(0o500)
    matches = correspondences(frames, layers)
    for name, data in (("frames", plan), ("matches", matches)):
        path = root / (name + ".json")
        path.write_text(json.dumps(data))
        path.chmod(0o400)
    return frames, matches


def correspondences(frames, layers):
    # Establish exact cross-view patch matches before invocation. Exclude
    # occlusions, low-contrast patches and matches outside the common field.
    matches = []
    for y in range(14, 244, 21):
        for x in range(104, 372, 21):
            step = int(layers[0][y, x])
            patch = frames[0][y-4:y+5, x-4:x+5]
            track = [(i, x-i*step, y) for i in range(5)]
            if all(np.all(layers[i][y-4:y+5, u-4:u+5] == step)
                   and np.array_equal(patch, frames[i][y-4:y+5, u-4:u+5])
                   for i, u, _ in track) and patch.std() > 12:
                matches.append(track)
    require(len(matches) >= 32 and {track[0][1]-track[1][1] for track in matches} == {10, 15, 24},
            "insufficient independent matches")
    return matches
