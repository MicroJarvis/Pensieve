#!/usr/bin/env python3
"""Offline pinned seed oracle. No live reference object/runtime is linked."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile

PIN = "9a24f09927944a795e7ba1bd8243a625bf419479"


def output(args):
    return subprocess.check_output(args, text=True).strip()


def main():
    reference = os.environ.get("SPIRULA_REFERENCE_REPO")
    if not reference:
        raise SystemExit("set SPIRULA_REFERENCE_REPO to a repository containing the pin")
    if platform.system() != "Darwin":
        raise SystemExit("this capture profile requires macOS clang/libc++; other profiles are separate oracles")
    if output(["git", "-C", reference, "rev-parse", f"{PIN}^{{commit}}"]) != PIN:
        raise SystemExit("pinned reference commit not found")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    driver = Path(__file__).resolve().with_name("main.cpp")
    with tempfile.TemporaryDirectory(prefix="spirula-seed-golden-") as directory:
        root = Path(directory)
        archive = root / "source.tar"
        subprocess.run(["git", "-C", reference, "archive", "-o", str(archive), PIN, "src"], check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(root)], check=True)
        flags = ["-std=gnu++17", "-O3", "-DNDEBUG", "-DSS_BACKEND_VULKAN", "-DSS_DEFAULT_LANG=en",
                 "-ffunction-sections", "-fdata-sections", "-I" + str(root / "src")]
        original = root / "src/app/TrainerCore.cpp"
        for source, name in [(original, "reference"), (driver, "observer")]:
            subprocess.run(compiler + flags + ["-c", str(source), "-o", str(root / (name + ".o"))], check=True)
        binary = root / "oracle"
        subprocess.run(compiler + ["-Wl,-dead_strip", str(root / "reference.o"),
                                  str(root / "observer.o"), "-o", str(binary)], check=True)
        result = json.loads(output([str(binary)]))
        result.update({
            "schema": "spirula.seed_splats_golden.v1",
            "reference_commit": PIN,
            "reference_src_tree": output(["git", "-C", reference, "rev-parse", f"{PIN}:src"]),
            "reference_source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "observer_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
            "compiler_profile": "macOS clang/libc++, gnu++17, O3, no fast-math; fresh archived TrainerCore.cpp; dead_strip",
            "compiler_version": output(compiler + ["--version"]).splitlines()[0],
            "tensor_encoding": "f32 bit patterns as u32; native arrays including zero capacity tail; WXYZ",
        })
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
