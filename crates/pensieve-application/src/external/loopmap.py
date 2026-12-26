"""Embedded #125 macOS supervisor. No discovery, fallback, or remote inputs."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys

AUTH = "cbaa0f00b4dee0d4934c3edac2d346c578cf29de3d68d2a56611ad3b3b64bf37"
BASE = Path(pwd.getpwuid(os.getuid()).pw_dir) / "Projects/loopmap-local"
REPO = BASE / "repo"
PYTHON = BASE / ".venv/bin/python"
SITE = BASE / ".venv/lib/python3.12/site-packages"
MODEL = BASE / "model.safetensors"
FLAGS = ["--device", "cpu", "--steps", "8", "--long-side", "384", "--resize-policy", "strict",
         "--num-gpus", "1", "--accelerate", "off", "--memory-efficient", "off"]


def check(test, category):
    if not test:
        raise ValueError(category)


def owner(file):
    check(file.is_file() and not file.is_symlink() and file.stat().st_uid == os.getuid()
          and file.stat().st_mode & 0o077 == 0 and file.stat().st_size == 32, "permission")
    host = re.search(rb'IOPlatformUUID" = "([^"]+)', subprocess.check_output(
        ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"])).group(1)
    check(hashlib.sha256(file.read_bytes() + host + str(os.getuid()).encode()).hexdigest() == AUTH,
          "research scope")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree(root):
    items = []
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or path.name == ".DS_Store":
            continue
        if path.is_symlink():
            check(path.resolve().is_relative_to(root), "external link")
            value = str(path.readlink())
        elif path.is_file():
            value = digest(path)
        else:
            check(path.is_dir(), "file type")
            continue
        items.append([str(path.relative_to(root)), value])
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def inventory():
    check(os.uname().machine == "arm64" and os.uname().sysname == "Darwin", "host")
    check(MODEL.is_file() and not MODEL.is_symlink() and MODEL.stat().st_uid == os.getuid()
          and MODEL.stat().st_mode & 0o077 == 0 and MODEL.stat().st_size == 4584798212, "model")
    return dict(code=tree(REPO / "loopmap"), license=digest(REPO / "LICENSE"),
                python=digest(PYTHON), runtime=tree(PYTHON.resolve().parents[1] / "lib"),
                dependencies=tree(SITE), checkpoint=digest(MODEL),
                args=hashlib.sha256(json.dumps(FLAGS).encode()).hexdigest())


PINS = dict(
    code="2287e76d94ee8717b5a5ee3db2054ebfc6b76fa0587fd302e3e6e42566e33aa6",
    license="27696e51930daf5d24222e2d9d65339f529153e853de0e2eb457133a1a6f5239",
    python="2ac264e10f55f16887712dfd5e331e0350c5806a09320420a4e9cbf3ecb7955e",
    runtime="fee35106b3ec4f1be74e8dbf1a5bb7d5a158a16c4a17acf1e9e58f5181e1ea4e",
    dependencies="f98bcc93ec2075e595d1716599ad1a72400fe24ae0140ef9d47d16984924ae77",
    checkpoint="7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57",
    args="caa5460d540b6b016742d483e9e7fb8b7fce383b6ba9b6ace3e9a9210f74c808",
)
FRAMES = "264f56446cf473106d16ba60193b280cbf820f36ff8d0672066040b199e324ac"
MATCHES = "187afad9530fe94e54e483725e59573aef0952d15ac62d6d0aef50f1bcedd575"
PROFILE = """
(version 1)
(allow default)
(deny network*)
(deny file-read-data)
(deny file-write*)
(allow file-read-data
    (literal "/") (literal "/dev/zero") (subpath "/private/preboot")
    (subpath "/System") (subpath "/usr") (subpath "/private/etc")
    (subpath "/private/var/db/timezone") (subpath "/Library/Apple")
    (literal "/dev/null") (literal "/dev/random") (literal "/dev/urandom")
    (literal (param "REPO")) (subpath (param "CODE")) (subpath (param "SITE"))
    (subpath (param "RUNTIME")) (literal (param "MODEL")) (subpath (param "IMAGES"))
    (subpath (param "WORK")))
(allow file-write* (subpath (param "WORK")) (literal "/dev/null"))
"""
BOOT = """import runpy,sys
sys.path[:0] = sys.argv[1:3]
del sys.argv[1:3]
runpy.run_module("loopmap.cli.infer", run_name="__main__")
"""


def inputs(root):
    check(root.is_dir() and root.stat().st_uid == os.getuid() and root.stat().st_mode & 0o077 == 0
          and re.fullmatch("job-[0-9a-f]{32}", root.name), "job")
    for name, expected in (("frames.json", FRAMES), ("matches.json", MATCHES)):
        p = root / name
        check(p.is_file() and not p.is_symlink() and p.stat().st_size <= 32768
              and digest(p) == expected, "input plan")
    images = root / "images"
    plan = json.loads((root / "frames.json").read_text())
    check(not images.is_symlink() and images.stat().st_mode & 0o277 == 0
          and sorted(f.name for f in images.iterdir()) == [r[0] for r in plan], "frame list")
    for name, _, _, expected in plan:
        f = images / name
        check(f.is_file() and not f.is_symlink() and f.stat().st_mode & 0o277 == 0
              and f.stat().st_size <= 320000 and digest(f) == expected, "frame")


def command(root, work):
    params = dict(REPO=REPO, CODE=REPO / "loopmap", SITE=SITE,
                  RUNTIME=PYTHON.resolve().parents[1], MODEL=MODEL, IMAGES=root / "images", WORK=work)
    args = ["/usr/bin/sandbox-exec"]
    for key, path in params.items():
        args.extend(["-D", f"{key}={path}"])
    return args + ["-p", PROFILE, str(PYTHON.resolve()), "-I", "-S", "-B", "-X",
                   f"pycache_prefix={work}/cache", "-c", BOOT, str(REPO), str(SITE),
                   "--checkpoint", str(MODEL), "--images", str(root / "images"),
                   "--output", str(work / "scene.npz"), *FLAGS]


def fingerprints(pins):
    check(pins == PINS, "installation fingerprint")


def preflight(root, pins):
    owner(root.parent / "authority")
    fingerprints(pins)
    inputs(root)


def launch(root):
    check(sys.argv[0] == "-c" and sys.flags.isolated and sys.flags.no_site
          and sys.dont_write_bytecode, "requires isolated supervisor")
    owner(root.parent / "authority")
    preflight(root, inventory())
    work = Path.cwd()
    check(work.parent.stat().st_mode & 0o077 == 0 and not any(work.iterdir()), "workspace")
    os.umask(0o077)
    args = command(root, work)
    env = environment(work)
    receipt = dict(job=root.name, frames=FRAMES, matches=MATCHES, pins=PINS, argv=args, env=env)
    with (work.parent / "launch.json").open("x") as stream:
        json.dump(receipt, stream)
    os.execve(args[0], args, env)


def environment(work):
    return dict(HOME=str(work), TMPDIR=str(work), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="6")


if __name__ == "__main__":
    try:
        launch(Path(sys.argv[1]))
    except (ValueError, OSError, IndexError, AttributeError, subprocess.SubprocessError) as failure:
        sys.exit(str(failure) if type(failure) is ValueError else "local review failed")
