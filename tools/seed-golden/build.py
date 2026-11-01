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


def original_block(source, marker, terminator):
    """Observe an exact pinned inline block without pulling in Vulkan runtime headers."""
    if source.count(marker) != 1:
        raise RuntimeError("pinned color-spec seam must be unique")
    start = source.index(marker)
    at = source.index("{", start)
    depth = 1
    end = at + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    if not source[end:].startswith(terminator):
        raise RuntimeError("pinned color-spec seam terminator differs")
    return source[start:end] + terminator


def main():
    reference = os.environ.get("SPIRULA_REFERENCE_REPO")
    if not reference:
        raise SystemExit("set SPIRULA_REFERENCE_REPO to a repository containing the pin")
    if platform.system() != "Darwin":
        raise SystemExit("this capture profile requires macOS clang/libc++; other profiles are separate oracles")
    if output(["git", "-C", reference, "rev-parse", f"{PIN}^{{commit}}"]) != PIN:
        raise SystemExit("pinned reference commit not found")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    mode = sys.argv[1] if len(sys.argv) == 2 else "seed"
    if len(sys.argv) > 2 or mode not in ("seed", "colors"):
        raise SystemExit("usage: build.py [seed|colors]")
    driver = Path(__file__).resolve().with_name("colors.cpp" if mode == "colors" else "main.cpp")
    with tempfile.TemporaryDirectory(prefix="spirula-seed-golden-") as directory:
        root = Path(directory)
        archive = root / "source.tar"
        subprocess.run(["git", "-C", reference, "archive", "-o", str(archive), PIN, "src"], check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(root)], check=True)
        common = root / "src/backend/vulkan/kernels/KernelCommon.h"
        common_text = common.read_text()
        # The struct and inline function are unmodified archived source. The
        # intervening device-buffer helpers and Vulkan runtime are not needed.
        (root / "color_spec_observer.h").write_text(
            "namespace vkk {\n"
            + original_block(common_text, "struct ColorSpec {", ";") + "\n"
            + original_block(common_text, "inline ColorSpec color_spec(", "")
            + "\n}\n"
        )
        flags = ["-std=gnu++17", "-O3", "-DNDEBUG", "-DSS_BACKEND_VULKAN", "-DSS_DEFAULT_LANG=en",
                 "-ffunction-sections", "-fdata-sections", "-I" + str(root / "src"), "-I" + str(root)]
        original = root / "src/app/TrainerCore.cpp"
        if mode == "colors":
            # Exact production class; the original TU also retains it inside
            # seed_splats. This seam observes arbitrary float inputs without
            # replacing the seeding implementation or linking a GPU runtime.
            (root / "point_color_observer.h").write_text(
                "namespace spirula {\n"
                + original_block(original.read_text(), "class PointToSplat {", ";")
                + "\n}\n"
            )
        for source, name in [(original, "reference"), (driver, "observer")]:
            subprocess.run(compiler + flags + ["-c", str(source), "-o", str(root / (name + ".o"))], check=True)
        binary = root / "oracle"
        subprocess.run(compiler + ["-Wl,-dead_strip", str(root / "reference.o"),
                                  str(root / "observer.o"), "-o", str(binary)], check=True)
        result = json.loads(output([str(binary)]))
        result.update({
            "schema": "spirula.seed_colors_golden.v1" if mode == "colors" else "spirula.seed_splats_golden.v1",
            "reference_commit": PIN,
            "reference_src_tree": output(["git", "-C", reference, "rev-parse", f"{PIN}:src"]),
            "reference_source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "reference_color_basis_sha256": hashlib.sha256((root / "src/core/ColorBasis.h").read_bytes()).hexdigest(),
            "reference_kernel_common_sha256": hashlib.sha256(common.read_bytes()).hexdigest(),
            "color_spec_seam_sha256": hashlib.sha256((root / "color_spec_observer.h").read_bytes()).hexdigest(),
            "observer_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
            "compiler_profile": "macOS clang/libc++, gnu++17, O3, no fast-math; fresh archived TrainerCore.cpp; dead_strip",
            "compiler_version": output(compiler + ["--version"]).splitlines()[0],
            "tensor_encoding": "f32 bit patterns as u32; native arrays including zero capacity tail; WXYZ",
        })
        if mode == "colors":
            result.update({
                "reference_color_space_sha256": hashlib.sha256((root / "src/core/ColorSpace.h").read_bytes()).hexdigest(),
                "point_to_splat_seam_sha256": hashlib.sha256((root / "point_color_observer.h").read_bytes()).hexdigest(),
            })
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
