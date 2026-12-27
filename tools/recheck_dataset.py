#!/usr/bin/env python3
"""Fresh #127 CPU replay using only project-generated rasters and the locked build."""
import hashlib
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile

from check_deps import ROOT, require

TARGET = "aarch64-apple-darwin"
MASK64 = (1 << 64) - 1


def epoch(seed, number):
    # Independent integer calculation for the documented ordering contract.
    order = [41, 93, 17, 3]
    initial = seed ^ (number * 0xd1342543de82ef95 & MASK64)
    for k, end in enumerate(range(3, 0, -1), start=1):
        value = (initial + k * 0x9e3779b97f4a7c15) & MASK64
        for shift, factor in [(30, 0xbf58476d1ce4e5b9), (27, 0x94d049bb133111eb)]:
            value = ((value ^ (value >> shift)) * factor) & MASK64
        index = ((value ^ (value >> 31)) * (end + 1)) // (1 << 64)
        order[index], order[end] = order[end], order[index]
    return order


PREFIX = "dataset::tests::"


def replay(seed):
    yield "split [41, 93, 17, 3] [8, 62]"
    plan = [(seed, 1, 0, 12), (seed, 3, 0, 12), (seed, 2, 0, 5), (seed, 2, 5, 12)]
    if seed == 127:
        plan.append((MASK64 ^ seed, 2, 0, 12))
    for key, limit, start, stop in plan:
        for position in range(start, stop):
            e, offset = divmod(position, 4)
            image = epoch(key, e)[offset]
            pixels = []
            for i in range(6):
                if image == 17:
                    pixels.extend([(c * 128 + 127) // 255 for c in (17, 77, 103)] + [128])
                else:
                    pixels.extend([image, 77, 103, 255 if image == 3 else image + i])
            yield f"ready {limit} {limit}"
            flags = {3: "false false", 17: "false true"}.get(image, "true true")
            yield f"sample {position} {image} {flags} {pixels}"
        yield f"full {limit} {limit}"
        yield f"cancel {stop} 0 0"


def required(seed):
    pixels = [c for i in range(6) for c in (7 + 37*i, 231 - 31*i, 17 + 9*i, 51*i)]
    return {
        "bounded_decodes": [f"decodes {c} {c} {c+1}" for c in (1, 2, 3)],
        "camera_mapping": [f"camera {i} {4 if i == 93 else 3}" for i in epoch(0, 0)],
        "epoch_resume": [f"resume {4*n} {epoch(0, n)}" for n in (1, 2)],
        "error_file": ["mask error mask-93.png"],
        "errors_stop_at_failed_cursor": [
            "failed 10 0 MaskFormat",
            "failed 9 0 MaskSize { expected: [3, 2], actual: [2, 2] }",
            "failed 9 0 CameraSize { expected: [3, 2], actual: [1, 1] }",
            "failed 9 0 UnsupportedFormat",
        ],
        "hard_links": [],
        "held_out_unopened": [f"held {f} opened false" for f in ("62.png", "mask-62.png")],
        "in_flight": [f"opened {f} {c} 0 1 drained 0 0"
                      for c in (1, 2, 3) for f in ("41.png", "mask-41.png")],
        "pixel_alignment": [f"aligned {pixels}"],
        "replace_loader": [],
        "slow_consumer": list(replay(seed)),
        "split_and_limits": [],
        "wide_ids": ["epoch [3, 17, 93, 4294967304] held 8"],
    }


def inventory(listing):
    lines = listing.decode().splitlines()
    names = [line.removesuffix(": test") for line in lines[:-2]]
    require(len(names) == len(set(names)) and all(names), "duplicate or empty test name")
    require(lines == [f"{name}: test" for name in names] + ["", f"{len(names)} tests, 0 benchmarks"],
            "invalid test inventory")
    require({PREFIX + name for name in required(127)} <= set(names), "missing required test")
    return names


def verify(seed, listing, code, out, err):
    names = inventory(listing)
    checks = {PREFIX + name: body for name, body in required(seed).items()}
    verify_tests(names, checks, code, out, err)


def verify_tests(names, checks, code, out, err):
    require(type(code) is int and code == 0 and err == b"", "unexpected process result")
    count = len(checks)
    lines = ["", f"running {count} test" + ("s" if count != 1 else "")]
    for name, body in sorted(checks.items()):
        lines.append(f"test {name} ... " + "\n".join([*body, "ok"]))
    trace = ("\n".join(lines) + "\n\n").encode()
    require(out.startswith(trace), "dataset trace mismatch")
    summary = (f"test result: ok. {count} passed; 0 failed; 0 ignored; 0 measured; "
               f"{len(names)-count} filtered out; finished in ").encode()
    require(re.fullmatch(re.escape(summary) + rb"[0-9]+\.[0-9]+s\n\n", out[len(trace):]),
            "invalid test summary or extra output")


def controls(seed, listing, out):
    def reject(label, changed, code=0, err=b"", manifest=listing):
        require(manifest != listing or changed != out or type(code) is not int or code or err, "ineffective mutation")
        try:
            verify(seed, manifest, code, changed, err)
        except ValueError:
            print("Rejected", label)
        else:
            raise ValueError(f"accepted forged evidence: {label}")

    for label, pattern, change in [
        ("error moved cursor", rb"failed 10 0", b"failed 11 0"),
        ("wrong diagnosis", rb"MaskSize", b"CameraSize"),
        ("missing test", rb"test dataset::tests::split_and_limits .*\n", b""),
        ("duplicate sample", rb"sample 0 .*\n", rb"\g<0>\g<0>"),
        ("held-out", rb"sample 1 \d+", b"sample 1 62"),
        ("split", rb"\[8, 62\]", b"[62, 8]"),
        ("mask byte", rb"77, 103, 41,", b"77, 103, 0,"),
        ("mask mode", rb"true true", b"false true"),
        ("image", rb"9, 39, 52", b"17, 77, 103"),
        ("cursor", rb"sample 5 ", b"sample 4 "),
        ("over capacity", rb"ready 1 1", b"ready 1 2"),
        ("no saturation", rb"full 3 3", b"full 2 2"),
        ("not drained", rb"cancel 12 0 0", b"cancel 12 0 1"),
        ("advanced on cancel", rb"cancel 5 0 0", b"cancel 6 0 0"),
        ("failed", rb"0 failed", b"1 failed"),
        ("ignored", rb"0 ignored", b"1 ignored"),
    ]:
        reject(label, re.sub(pattern, change, out, count=1))
    reject("truncated", out[:-1])
    reject("extra output", out + b"ok\n")
    reject("marker only", b"PASS #127\n")
    reject("exit", out, 1)
    reject("boolean exit", out, False)
    reject("stderr", out, err=b"warning")


    for label, pattern, change in [
        ("wrong filtered", rb"\d+ filtered out", b"999999 filtered out"),
        ("wrong total", rb"running \d+ tests", b"running 999999 tests"),
        ("wrong passed", rb"\d+ passed", b"999999 passed"),
        ("duplicate test", rb"test dataset::tests::hard_links .*\n", rb"\g<0>\g<0>"),
        ("wrong identity", rb"::hard_links ", b"::wide_ids "),
        ("truncated ID", rb"4294967304", b"8"),
        ("extra decode", rb"decodes 3 3 4", b"decodes 3 4 5"),
        ("lost reservation", rb"png 2 0 1", b"png 2 0 0"),
        ("opened holdout", rb"opened false", b"opened true"),
        ("first camera", rb"camera 93 4", b"camera 93 3"),
        ("wrong file", rb"error mask-93", b"error 93"),
        ("mirrored", rb"7, 231, 17, 0", b"81, 169, 35, 0"),
        ("wrong epoch", rb"resume 4 \[41", b"resume 4 [17"),
    ]:
        reject(label, re.sub(pattern, change, out, count=1))
    for label, replacement in [("missing identity", b"extra"), ("duplicate identity", b"wide_ids")]:
        reject(label, out, manifest=listing.replace(b"hard_links", replacement, 1))
    reject("inventory total", out, manifest=listing.replace(b" tests,", b"0 tests,", 1))


def main():
    training = sys.argv[1:] == ["--purpose", "internal-training", "--sample", "synthetic-97",
                                 "--contains-weights"]
    require(len(sys.argv) == 1 or training, "fresh default or declared local synthetic replay only")
    parent = ROOT / "target/127/R2"
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=parent, prefix="dataset-"))
    print(folder, flush=True)
    build = ["cargo", "test", "--workspace", "--offline", "--locked", "--target", TARGET,
             "--lib", "--no-run", "--message-format=json"]
    target = ROOT / "target"
    if training:
        target /= "internal-training"
        build.extend(["--features", "pensieve-brush/internal-training"])
    require(target.resolve() == target, "redirected build directory")
    build.extend(["--target-dir", str(target)])
    messages = subprocess.check_output(build, cwd=ROOT)
    (folder / "build.jsonl").write_bytes(messages)
    artifacts = [row for row in map(json.loads, messages.splitlines()) if row["reason"] == "compiler-artifact"]
    brush, = [row for row in artifacts if row["target"]["name"] == "pensieve_brush" and row.get("executable")]
    require(("internal-training" in brush["features"]) == training, "wrong adapter configuration")
    probe, = [Path(row["executable"]).resolve(strict=True) for row in artifacts
              if row["target"]["name"] == "pensieve_application" and row.get("executable")]
    require(probe.is_relative_to(target / TARGET / "debug"), "unexpected test executable")
    with probe.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    base = {"PATH": str(folder), "TMPDIR": str(folder)}

    def capture(label, args, env):
        run = subprocess.run(args, cwd=folder, env=env, capture_output=True, timeout=30)
        record = dict(build=build, args=args, sha256=digest, env=env, code=run.returncode)
        (folder / f"{label}.json").write_text(json.dumps(record, indent=2))
        (folder / f"{label}.stdout").write_bytes(run.stdout)
        (folder / f"{label}.stderr").write_bytes(run.stderr)
        return run

    listed = capture("list", [str(probe), "--list", "--color=never"], base)
    require(listed.returncode == 0 and not listed.stderr, "listing failed")
    names = inventory(listed.stdout)
    selected = sorted(PREFIX + name for name in required(127))
    args = [str(probe), "--exact", "--test-threads=1", "--color=never"]
    # Keep additional dataset tests under normal libtest capture. Their own
    # diagnostics need not follow the required per-sample output protocol.
    extra = sorted(n for n in names if n.startswith(PREFIX) and n not in selected)
    if extra:
        run = capture("extra", [*args, *extra], base)
        verify_tests(names, dict.fromkeys(extra, ()), run.returncode, run.stdout, run.stderr)
    for seed in (127, (1 << 63) | secrets.randbits(63)):
        run = capture(seed, [*args, "--nocapture", *selected], {**base, "PENSIEVE_127_SEED": str(seed)})
        verify(seed, listed.stdout, run.returncode, run.stdout, run.stderr)
        print(f"Accepted seed {seed}")
        controls(seed, listed.stdout, run.stdout)
    with probe.open("rb") as src:
        require(hashlib.file_digest(src, "sha256").hexdigest() == digest, "test executable changed")
    print("PASS #127 CPU ordering, split, masks, pressure, cancellation and resume", folder)


if __name__ == "__main__":
    main()
