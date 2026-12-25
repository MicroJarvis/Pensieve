"""Mutate copies of the current run only. Any accepted corruption fails the replay."""
import json
import re
import shutil

from check_deps import require
from recheck_scene import IMAGES, capture, check_image, check_rows, check_trace


def controls(out, raw, trace, nonce, pid):
    cases = []

    def reject(name, check, *args):
        try:
            check(*args)
        except ValueError as error:
            cases.append(f"rejected {name} ({error})")
        else:
            raise ValueError("accepted " + name)

    def mutate(step, index, value):
        rows = list(map(json.loads, raw.splitlines()))
        record = rows[step + 1]
        require(json.dumps(value) != json.dumps(record[index]), "ineffective mutation")
        record[index] = value
        return "\n".join(map(json.dumps, rows))

    # A successful process with no test execution, stale run and wrong child.
    noop = out / "no-op"
    noop.mkdir()
    reject("no-op child", capture, noop, shutil.which("true"))
    reject("wrong nonce", check_rows, raw, "stale", pid)
    reject("wrong PID", check_rows, raw, nonce, pid + 1)
    lines = raw.splitlines()
    for name, data in [
        ("empty", ""), ("summary only", lines[-1]), ("no steps", lines[0] + "\n" + lines[-1]),
        ("missing row", "\n".join(lines[:7] + lines[8:])),
        ("duplicate row", "\n".join(lines[:7] + lines[6:])),
        ("swapped", "\n".join(lines[:6] + [lines[7], lines[6]] + lines[8:])),
        ("truncated", raw[:-3]), ("extra field", raw.replace('["amber"', '[0,"amber"', 1)),
    ]:
        reject(name, check_rows, data, nonce, pid)
    for name, step, index, value in [
        ("bool as ID", 4, 2, True), ("float as ID", 0, 2, 3.0), ("string frame", 0, 10, "1"),
        ("integer visibility", 0, 5, [1, True, True]), ("null properties", 0, 7, None),
        ("selection", 6, 2, 4), ("preview", 7, 3, 2), ("parent", 0, 4, [0, 1, 1]),
        ("mixed visibility", 8, 6, [True, False, True, False, False, True]),
        ("lost child switch", 21, 5, [True]*6), ("stale asset", 9, 9, 1),
        ("zero pixels", 0, 12, 0), ("camera reset", 32, 11, 4.0),
        ("fake completion", 10, 13, 88), ("non-finite", 0, 11, float("nan")),
    ]:
        reject(name, check_rows, mutate(step, index, value), nonce, pid)
    for step in (32, 33, 34):
        reject(f"wrong error {step}", check_rows, mutate(step, 8, "Invalid PLY"), nonce, pid)
    for step in (0, 4):
        props = json.loads(lines[step+1])[7]
        for index in range(len(props)):
            changed = props.copy()
            changed[index] += "?"
            reject(f"inspector {step} field {index}", check_rows,
                   mutate(step, 7, changed), nonce, pid)

    for prefix in ("scene begin", "scene end", "trusted request", "viewport read",
                   "viewport submitted", "render submit", "ui paint", "ui complete",
                   "wgpu_event=ComputePass::dispatch", "wgpu_event=RenderPass::draw 6",
                   "egui unregister"):
        truncated, n = re.subn("^" + re.escape(prefix) + r".*\n", "", trace, count=1, flags=re.M)
        require(n == 1, f"missing control site {prefix}")
        reject("missing " + prefix, check_trace, truncated, nonce)
    reject("forged draw count", check_trace,
           trace.replace("RenderPass::draw 6 5", "RenderPass::draw 6 2", 1), nonce)
    reject("wrong device", check_trace,
           trace.replace("ui complete image=User(1) binding=", "ui complete image=User(1) binding=9", 1), nonce)
    reject("no Metal", check_trace, "", nonce)
    pixels = (out / "frames/0.rgba").read_bytes()
    digest = IMAGES[1, 4.][1]
    reject("missing pixels", check_image, 0, b"", digest)
    reject("changed pixel", check_image, 0, b"\x01" + pixels[1:], digest)
    reject("copied hidden frame", check_image, 0, (out / "frames/2.rgba").read_bytes(), digest)
    check_rows(raw, nonce, pid)
    check_trace(trace, nonce)
    check_image(0, pixels, digest)
    (out / "controls.log").write_text("\n".join(cases) + "\n")
    print(f"PASS unmodified replay and {len(cases)} negative controls")
