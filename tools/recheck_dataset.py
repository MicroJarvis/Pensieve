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


def expected(seed):
    yield ""
    yield "running 3 tests"
    yield "test dataset::tests::errors_stop_at_failed_cursor ... failed 10 0 MaskFormat"
    yield "failed 9 0 MaskSize { expected: [3, 2], actual: [2, 2] }"
    yield "failed 9 0 CameraSize { expected: [3, 2], actual: [1, 1] }"
    yield "failed 9 0 UnsupportedFormat"
    yield "ok"
    yield "test dataset::tests::slow_consumer ... split [41, 93, 17, 3] [8, 62]"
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
    yield "ok"
    yield "test dataset::tests::split_and_limits ... ok"
    yield ""


def verify(seed, code, out, err):
    require(type(code) is int and code == 0 and err == b"", "unexpected process result")
    trace = ("\n".join(expected(seed)) + "\n").encode()
    require(out.startswith(trace), "dataset trace mismatch")
    require(re.fullmatch(rb"test result: ok\. 3 passed; 0 failed; 0 ignored; 0 measured; "
                         rb"[0-9]+ filtered out; finished in [0-9]+\.[0-9]+s\n\n", out[len(trace):]),
            "invalid test summary or extra output")


def controls(seed, out):
    def reject(label, changed, code=0, err=b""):
        require(changed != out or type(code) is not int or code or err, "ineffective mutation")
        try:
            verify(seed, code, changed, err)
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


def main():
    require(len(sys.argv) == 1, "fresh captures only")
    parent = ROOT / "target/127"
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=parent, prefix="dataset-"))
    print(folder, flush=True)
    build = ["cargo", "test", "--workspace", "--offline", "--locked", "--target", TARGET,
             "--lib", "--no-run", "--message-format=json"]
    messages = subprocess.check_output(build, cwd=ROOT)
    (folder / "build.jsonl").write_bytes(messages)
    probe, = [Path(row["executable"]).resolve(strict=True) for row in map(json.loads, messages.splitlines())
              if row.get("target", {}).get("name") == "pensieve_application" and row.get("executable")]
    require(probe.is_relative_to(ROOT / "target" / TARGET / "debug"), "unexpected test executable")
    args = [str(probe), "dataset::tests::", "--nocapture", "--test-threads=1", "--color=never"]
    with probe.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    for seed in (127, (1 << 63) | secrets.randbits(63)):
        env = {"PENSIEVE_127_SEED": str(seed), "PATH": str(folder), "TMPDIR": str(folder)}
        run = subprocess.run(args, cwd=folder, env=env, capture_output=True, timeout=30)
        record = dict(build=build, args=args, sha256=digest, env=env, code=run.returncode)
        (folder / f"{seed}.json").write_text(json.dumps(record, indent=2))
        (folder / f"{seed}.stdout").write_bytes(run.stdout)
        (folder / f"{seed}.stderr").write_bytes(run.stderr)
        verify(seed, run.returncode, run.stdout, run.stderr)
        print(f"Accepted seed {seed}")
        controls(seed, run.stdout)
    print("PASS #127 CPU ordering, split, masks, pressure, cancellation and resume", folder)


if __name__ == "__main__":
    main()
