#!/usr/bin/env python3
"""Capture exact pinned DataManager using fresh native/observer objects and a verified archived portable library."""
import argparse
import hashlib
import json
import os
import runpy
import shlex
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "native-sampler-golden/build.py"))
sha, PIN = BASE["sha"], BASE["PIN"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--compile-build", type=Path, required=True)
    ap.add_argument("--portable-capture", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    repo = Path(os.environ["SPIRULA_REFERENCE_REPO"]).resolve(strict=True)
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        ap.error("root must be fresh and outside both repositories")
    root.mkdir(parents=True, exist_ok=False)
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == PIN
    assert not subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD", "--"])
    source, archive_hash, count = BASE["archive_source"](repo, root, False)
    build = args.compile_build.resolve(strict=True)
    commands = json.loads((build / "compile_commands.json").read_text())
    command = next(c for c in commands if c["file"].endswith("/data/DataManager.cpp"))
    original_source = Path(command["file"]).parents[2]
    for p in source.rglob("*"):
        if p.is_file():
            other = original_source / p.relative_to(source)
            assert other.is_file() and not other.is_symlink() and p.read_bytes() == other.read_bytes(), str(p)
    origin = args.portable_capture.resolve(strict=True)
    prior_text = (origin / "build-provenance.json").read_bytes()
    prior = json.loads(prior_text)
    assert prior["provenance"]["reference_commit"] == PIN
    assert prior["provenance"]["archive_sha256"] == archive_hash
    oldlib = origin / "libportable.a"
    assert sha(oldlib) == prior["provenance"]["portable_archive_sha256"]
    # Inspect every reused member against the earlier capture's recorded object
    # identity, even when its standalone build directory has been cleaned.
    names = [Path(p).name for p in prior["reused_object_sha256"]]
    assert len(names) == len(set(names))
    for path, digest in prior["reused_object_sha256"].items():
        raw = subprocess.check_output(["ar", "-p", str(oldlib), Path(path).name])
        assert hashlib.sha256(raw).hexdigest() == digest, path
    assert hashlib.sha256(subprocess.check_output(["ar", "-p", str(oldlib), "native.o"])).hexdigest() == prior["provenance"]["native_object_sha256"]
    tokens = shlex.split(command["command"])
    def compile_file(src, out):
        cmd = list(tokens)
        cmd[cmd.index("-c") + 1] = str(src)
        cmd[cmd.index("-o") + 1] = str(out)
        cmd = [t.replace(str(original_source), str(source)) for t in cmd]
        with (root / (out.stem + ".compile.log")).open("w") as log:
            subprocess.run(cmd, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
        return cmd
    obj, observer = root / "native.o", root / "observer.o"
    native_cmd = compile_file(source / "src/data/DataManager.cpp", obj)
    observer_cmd = compile_file(HERE / "schedule.cpp", observer)
    lib = root / "libportable.a"
    shutil.copyfile(oldlib, lib)
    subprocess.run(["ar", "rcs", str(lib), str(obj)], check=True)
    mvk = Path(os.environ["MOLTENVK_DIR"]).resolve(strict=True) / "MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a"
    libraries = [lib, build / "libss_backend_vulkan.a", build / "libss_i18n.a", mvk]
    binary = root / "observe"
    link = ["c++", "-O3", str(observer), *map(str, libraries)]
    for name in ["Metal", "Foundation", "QuartzCore", "IOSurface", "IOKit", "CoreGraphics", "AppKit", "CoreFoundation"]:
        link += ["-framework", name]
    link += ["-o", str(binary)]
    with (root / "link.log").open("w") as log:
        subprocess.run(link, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (root / "capture.log").open("w") as log:
        raw = subprocess.check_output([str(binary), str(root / "media")], stderr=log)
    BASE["archive_source"](repo, root, True)
    (root / "capture.json").write_bytes(raw)
    sdk = Path(subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()) / "usr/include/c++/v1"
    headers = ["sort.h", "make_heap.h", "sort_heap.h", "pop_heap.h", "push_heap.h", "sift_down.h", "partial_sort.h", "shuffle.h"]
    prov = {
        "reference_commit": PIN, "archive_sha256": archive_hash, "verified_source_files": count,
        "profile": "Apple libc++; actual CPU/no-validation DataManager heterogeneous uniform issue schedule; non-warp pinhole",
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "native_source_sha256": sha(source / "src/data/DataManager.cpp"), "native_object_sha256": sha(obj),
        "observer_sha256": sha(HERE / "schedule.cpp"), "build_script_sha256": sha(Path(__file__)),
        "included_observer_sha256": sha(HERE.parent / "native-batch-golden/schedule.cpp"),
        "binary_sha256": sha(binary), "portable_archive_sha256": sha(lib),
        "reused_portable_archive_sha256": sha(oldlib), "origin_provenance_sha256": hashlib.sha256(prior_text).hexdigest(),
        "linked_library_sha256": {p.name: sha(p) for p in libraries},
        "sort_header_sha256": {name: sha(sdk / "__algorithm" / name) for name in headers},
    }
    (root / "build-provenance.json").write_text(json.dumps({"provenance": prov, "native_compile": native_cmd, "observer_compile": observer_cmd, "link": link, "origin": prior}, indent=2) + "\n")
    capture = json.loads(raw)
    args.out.write_text(json.dumps({"schema": "spirula.native_heterogeneous_schedule.v1", "provenance": prov, "capture": capture}, separators=(",", ":")) + "\n")
    print(json.dumps({"out": str(args.out), "sha256": sha(args.out), "cases": len(capture["cases"]), "sort_cases": len(capture["sort_cases"])}))


if __name__ == "__main__":
    main()
