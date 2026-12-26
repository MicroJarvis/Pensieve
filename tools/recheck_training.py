#!/usr/bin/env python3
"""#128 and #129. Internal synthetic Metal replay only. Never package its test executable."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import check_admission as gate
import refinement_trace
from check_deps import ROOT, require
from recheck_dataset import epoch, verify_tests

PREFIX = "full_step::tests::"
CASE = PREFIX + "reference_and_mask"
FAULTS = {
    "mask": "masked RGB leaked into loss",
    "step": "step number drift",
    "rate": "learning rate drift",
    "parameter": "step rejected: NonFiniteParameter",
    "first": "step rejected: NonFiniteFirstMoment",
    "second": "step rejected: NonFiniteSecondMoment",
    "reference": "reference loss drift",
}


def inventory(data):
    lines = data.decode().splitlines()
    names = [line.removesuffix(": test") for line in lines[:-2]]
    require(len(names) == len(set(names)) and all(names), "invalid test names")
    require(lines == [f"{name}: test" for name in names] + ["", f"{len(names)} tests, 0 benchmarks"],
            "invalid test list")
    require({CASE, PREFIX + "input_boundary"} <= set(names), "missing training tests")
    return names


def finite(values, n, field):
    require(isinstance(values, list) and len(values) == n
            and all(type(x) in (float, int) and math.isfinite(x) for x in values), field)


def verify_update(previous, row, step):
    """Reconstruct each increment from the recorded moments, including reduced SH."""
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    b1 = 1 - f32(f32(0.9) ** step)
    b2 = 1 - f32(f32(0.999) ** step)
    position, rotation, scale, dc, rest, opacity = row["rates"]
    channels = (len(previous) - 44) // 4
    rates = ([position]*3 + [rotation]*4 + [scale]*3)*4
    rates += ([dc]*3 + [rest]*(channels - 3))*4 + [opacity]*4
    for i, rate in enumerate(rates):
        variance = i if i < 40 else 40 + (i-40)//channels if i < len(previous)-4 else i-len(previous)+48
        direction = (row["first"][i] / b1) / (math.sqrt(row["second"][variance] / b2) + 1e-15)
        updated = previous[i] - rate * direction
        require(abs(updated - row["parameters"][i]) <= 3e-6, f"Adam step {step}, lane {i}")


def trace(lines):
    require(len(lines) == 19, "incomplete or duplicate trajectory")

    def record(i, label):
        require(lines[i].startswith(label + " "), f"missing {label}")
        return json.loads(lines[i][len(label)+1:])

    masks = record(0, "MASK128")
    finite(masks, 5, "mask loss")
    base, hidden, active, all_rgb, revealed = masks
    require(abs(base - hidden) <= 2e-6 and active - base > 0.1 and revealed - all_rgb > 0.1,
            "mask contrasts")
    order = epoch(128, 0) + epoch(128, 1)
    for start, model, width in [(1, "Model", 92), (10, "Sparse", 56)]:
        init = record(start, "INIT128")
        cfg = {key.replace("-", "_"): value for key, value in init["config"].items()}
        require(init["seed"] == 128 and init["initial"] == model and init["moments"] == "empty"
                and init["mask"] == "Apply" and cfg["total_train_iters"] == 8
                and cfg["background_color"] == [0, 0, 0]
                and all(cfg[k] == 0 for k in ("mean_noise_weight", "background_noise_strength",
                                              "lpips_loss_weight", "ssim_weight", "match_alpha_weight",
                                              "min_scale_factor")), "initial configuration")
        finite(init["parameters"], width, "initial parameters")
        previous = init["parameters"]
        for step, sample in enumerate(order, 1):
            row = record(start + step, "STEP128")
            require(row["id"] == sample and row["step"] == row["reference_step"] == step
                    and 0 < row["visible"] <= 4, "batch order or step")
            loss, ref = row["loss"], row["reference_loss"]
            finite([loss, ref], 2, "loss")
            require(abs(loss - ref) <= 2e-6 + 1e-5 * abs(ref), "native loss")
            lr = cfg["lr_mean"] * (cfg["lr_mean_end"] / cfg["lr_mean"]) ** ((step-1) / 8)
            expected = [lr * init["extent"], cfg["lr_rotation"], cfg["lr_scale"],
                        cfg["lr_coeffs_dc"], cfg["lr_coeffs_dc"] / cfg["lr_coeffs_sh_scale"], cfg["lr_opac"]]
            for key in ("rates", "reference_rates"):
                finite(row[key], 6, key)
                require(all(a > 0 and abs(a-b) <= 1e-12 for a, b in zip(row[key], expected)), key)
            finite(row["parameters"], width, "parameters")
            finite(row["reference_parameters"], width, "native parameters")
            require(max(abs(x-y) for x, y in zip(row["parameters"], row["reference_parameters"])) <= 2e-4,
                    "native parameter drift")
            finite(row["first"], width, "first moment")
            finite(row["second"], 48, "second moment")
            require(0 <= row["max_delta"] <= 2e-4 and row["parameters"] != init["parameters"]
                    and any(row["first"]) and any(row["second"]) and min(row["second"]) >= 0, "update")
            verify_update(previous, row, step)
            previous = row["parameters"]


def replay(folder, probe, digest):
    env = {k: os.environ[k] for k in ("HOME", "PATH") if k in os.environ}
    env["TMPDIR"] = str(folder)
    base = [str(probe), "--color=never"]

    def capture(label, args, fault=None):
        settings = env if fault is None else {**env, "PENSIEVE_128_FAULT": fault}
        return run(folder, label, [*base, *args], settings, digest)

    listing = capture("list", ["--list"])
    require(listing.returncode == 0 and not listing.stderr, "listing failed")
    names = inventory(listing.stdout)
    options = ["--exact", "--test-threads=1"]
    extras = sorted(n for n in names if n.startswith(PREFIX) and n != CASE)
    # Additional tests have their own assertions and no trajectory protocol.
    extra = capture("additional", [*options, *extras])
    verify_tests(names, dict.fromkeys(extras, ()), extra.returncode, extra.stdout, extra.stderr)
    args = [*options, "--ignored", "--nocapture", CASE]

    def clean(label):
        result = capture(label, args)
        out = result.stdout.decode()
        prefix = f"\nrunning 1 test\ntest {CASE} ... "
        require(result.returncode == 0 and out.startswith(prefix), f"{label}: run failed")
        body = out[len(prefix):].split("\nok\n", 1)[0].splitlines()
        # Metal import and driver diagnostics use stderr. Preserve separately.
        verify_tests(names, {CASE: body}, result.returncode, result.stdout, b"")
        trace(body)
        print("PASS", label, flush=True)

    clean("baseline")
    for fault, reason in FAULTS.items():
        result = capture(fault, args, fault)
        summary = (f"test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; "
                   f"{len(names)-1} filtered out;")
        require(result.returncode == 101 and summary.encode() in result.stdout
                and f"test {CASE} ... ".encode() in result.stdout and reason.encode() in result.stderr
                and b"panicked at" in result.stderr, f"{fault}: unexpected exit or diagnosis")
        print("REJECT", fault, result.returncode, reason, flush=True)
        clean("restored-" + fault)
    result = capture("refinement", [*options, "--ignored", "--nocapture", refinement_trace.CASE])
    refinement_trace.verify(names, result)
    require(file_digest(probe) == digest, "probe changed during replay")
    print("PASS #129 native refinement, bidirectional replay and",
          len(refinement_trace.CONTROLS), "restored controls", flush=True)


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(folder, label, command, env=None, digest=None):
    path = folder / label
    record = dict(command=command, cwd=str(ROOT), env=env, sha256=digest)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2))
    with path.with_suffix(".stdout").open("xb") as out, path.with_suffix(".stderr").open("xb") as err:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err)
    path.with_suffix(".json").write_text(json.dumps({**record, "code": proc.returncode}, indent=2))
    return subprocess.CompletedProcess(command, proc.returncode, path.with_suffix(".stdout").read_bytes(),
                                       path.with_suffix(".stderr").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", required=True, choices=["internal-training"])
    parser.add_argument("--sample", required=True, choices=["synthetic-128"])
    parser.add_argument("--contains-weights", action="store_true", required=True)
    parser.add_argument("--brush", required=True, type=Path)
    args = parser.parse_args()
    root = ROOT / "target/128"
    require(root.resolve() == root and gate.TRAIN_TARGET.resolve() == gate.TRAIN_TARGET, "redirected output")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=root, prefix="steps-"))
    print(folder, flush=True)
    admission = run(folder, "admission", [
        sys.executable, "-B", "tools/check_isolation.py", "--purpose", args.purpose,
        "--sample", args.sample, "--contains-weights", "--brush", str(args.brush),
    ])
    require(admission.returncode == 0, "isolation failed")
    with (gate.TRAIN_OUTPUT / "cargo-test.jsonl").open() as messages:
        artifact, = [m for m in map(json.loads, messages) if m.get("executable")
                     and m["target"]["name"] == "pensieve_brush"]
    probe = Path(artifact["executable"]).resolve(strict=True)
    require(probe.is_relative_to(gate.TRAIN_TARGET / gate.TARGET / "debug")
            and "internal-training" in artifact["features"], "wrong executable")
    digest = file_digest(probe)
    pattern = rf"OK: local only {re.escape(str(probe))} full BPK at [0-9]+, sha256={digest}"
    require(re.search(pattern, admission.stdout.decode()), "unverified test executable")
    replay(folder, probe, digest)
    print("PASS #128", folder)


if __name__ == "__main__":
    main()
