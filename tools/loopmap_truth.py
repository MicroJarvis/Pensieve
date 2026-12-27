"""Independent geometry oracle for the fixed #125 three-plane scene."""
import numpy as np

from check_deps import require


def surface(j, x, y):
    # Front-to-back visibility at an integer grid sample.
    if 228 <= x + 24*j < 352 and 132 <= y < 242:
        return 24
    if 112 <= x + 15*j < 336 and 40 <= y < 208:
        return 15
    return 10


def truth(matches):
    require(len(matches) == 116, "truth count")
    layers = []
    for track in matches:
        require(len(track) == 5, "truth views")
        _, u, v = track[0]
        disparity = surface(0, u, v)
        layers.append(disparity)
        # Choose one arbitrary gauge. f=300 and baseline=1 give Z=f/disparity.
        z = 300 / disparity
        world = np.array([(u-192)*z/300, (v-128)*z/300, z])
        for j, (view, x, y) in enumerate(track):
            require(view == j and 4 <= x < 380 and 4 <= y < 252, "truth field")
            local = world - [j, 0, 0]
            pixel = local[:2] * 300 / local[2] + [192.5, 128.5]
            require(local[2] > 0 and np.linalg.norm(pixel - [x+.5, y+.5]) < 1e-10,
                    "truth projection")
            require(all(surface(j, x+dx, y+dy) == disparity
                        for dx in range(-4, 5) for dy in range(-4, 5)), "truth occlusion")
    return np.array(layers)


def audit(matches, arrays, report, *, slots=(0, 1, 2, 3, 4)):
    """Recompute from axial depth instead of exported world points."""
    layers = truth(matches)
    require(len(report) == 464, "audit count")
    require(sorted(slots) == list(range(5)), "slot mapping")
    poses = arrays["camera_to_world"][list(slots)].astype(float)
    k = arrays["intrinsics"][list(slots)].astype(float)
    # The native first slot may not be physical view 0. Change basis for
    # audit only. Scoring and publication use the original camera frame.
    left = np.linalg.inv(poses[0]) if slots[0] else np.eye(4)
    poses = left @ poses
    k[:, :2, 2] += .5
    require(np.all(k[:, :2, 2] == [192.5, 128.5]), "truth centers")
    rotation, centers = poses[:, :3, :3], poses[:, :3, 3]
    require(np.max(abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))) < 1e-5
            and np.min(np.linalg.det(rotation)) > .99999 and np.max(abs(poses[0]-np.eye(4))) < 1e-5,
            "truth rigid pose")
    discrepancies, violations = [], []
    for i, track in enumerate(matches):
        points = []
        for j, x, y in track:
            ray = np.linalg.inv(k[j]) @ [x+.5, y+.5, 1.]
            depth = float(arrays["depth"][slots[j], y, x])
            p = rotation[j] @ (ray * depth) + centers[j]
            require(np.allclose(p, left[:3, :3] @ arrays["points"][slots[j], y, x] + left[:3, 3], atol=1e-6, rtol=1e-5), "depth lookup")
            points.append(p)
        for j, x, y in track[1:]:
            a, b, measured, projected, error, relative = report[i*4+j-1]
            require((a, b, measured) == (i, j, [x, y]), "audit index")
            for scale in (1., 7.):
                local = rotation[j].T @ ((points[0]-centers[j]) * scale)
                require(local[2] > 0, "truth cheirality")
                pixel = (k[j] @ local)[:2] / local[2] - .5
                px = float(np.linalg.norm(pixel - measured))
                d = float(scale*np.linalg.norm(points[0]-points[j]) / local[2])
                discrepancies.append([np.linalg.norm(pixel-projected), abs(px-error), abs(d-relative)])
                require((px > 12, d > .25) == (error > 12, relative > .25), "audit verdict")
            if px > 12 or d > .25:
                violations.append([i, j, int(layers[i]), px, d])
    maximum = np.max(discrepancies, axis=0)
    require(np.all(maximum < [1e-3, 1e-3, 1e-5]), "independent disagreement")
    return dict(max_delta=maximum.tolist(), violations=violations)
