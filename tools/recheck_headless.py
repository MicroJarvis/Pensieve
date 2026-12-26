"""Fresh #117 Studio + standalone CLI replay on Apple Silicon, Python 3.11+ and Pillow."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys

from PIL import Image, ImageChops
from check_admission import ROOT, TARGET, WEIGHT, verify_payload
from check_deps import require
from check_isolation import scan_file, signatures
from recheck_navigation import check_frames
from recheck_viewport import executable, run

SIZE = (537, 295)
PLY = "bc142768bdf3f7fd499c0eefc57385a6ce8e071da7fdb9bd8652eaa2f402ec94"
# Actual Studio composite crops on M5 Max. Also checked analytically by #114.
REFERENCE = {
    180: "858523701cbe3d85f82393dd8d0d215cf4aadadc70b89b8bf96f7f2442a09f26",
    0: "132261ffe0e01cd5e6c746415a75117929aa96e22929e7961c3f88ee8a8bc6ce",
}


def desktop(stdout, stderr, status, nonce, pid):
    require(type(status) is int and status == 0, "Studio exit")
    require(stdout == (f'["start","{nonce}",{pid}]\n'
                       '["frame",5,180,537,295,5]\n["frame",6,0,537,295,5]\n'
                       f'["finish","{nonce}"]\n'), "Studio session or frames")
    require(stderr.endswith("PASS viewport reference\n") and "panicked" not in stderr,
            "incomplete Studio trace")
    check_frames(stderr, "reference")
    reads = [line for line in stderr.splitlines() if line.startswith("viewport read ")]
    require(reads == [f"viewport read generation={generation} slot={slot} frame={frame}"
                      for frame, (generation, slot) in enumerate(
                          [(1, 0), (1, 1), (1, 0), (2, 0), (2, 1), (2, 0)], 1)],
            "wrong Studio sample sequence")
    require(stderr.count("model attachment visible=true") == 5
            and stderr.count("model attachment visible=false") == 1, "missing Studio draw")
    check_upload(stderr)


def check_upload(trace):
    require(re.findall(r"^model field=(\d+) offset=\d+ bytes=(\d+)", trace, re.M)
            == [("0", "200"), ("1", "60"), ("2", "20")], "wrong upload evidence")


def compare(yaw, raw, png):
    require(sha256(raw).hexdigest() == REFERENCE[yaw], "Studio reference changed")
    ref = Image.frombytes("RGBA", SIZE, raw).convert("RGB")
    with BytesIO(png) as data:
        with Image.open(data, formats=["PNG"]) as image:
            require(image.size == SIZE and image.mode == "RGB" and image.n_frames == 1,
                    "wrong PNG geometry or format")
            image.verify()
        require(data.read() == bytes.fromhex("ae426082"), "missing PNG IEND CRC or trailing bytes")
    with Image.open(BytesIO(png)) as image:
        worst = [maximum for _, maximum in ImageChops.difference(ref, image).getextrema()]
    require(max(worst) <= 2, f"RGB difference {worst} exceeds 2")
    return worst


def cases(out):
    model = str(out / "studio.ply")

    def render(path, camera="0 0 0", size="537 295", source=model):
        return ["render", source, "--camera", *camera.split(), "--size", *size.split(),
                "--output", str(out / path)]

    yield "inspect", ["inspect", model], None
    for yaw in REFERENCE:
        yield f"render-{yaw}", render(f"{yaw}.png", f"{yaw} 0 0"), None
    yield "missing", ["inspect", str(out / "missing.ply")], ("load", "Cannot read PLY file")
    yield "broken", render("bad.png", source=str(out / "broken.ply")), ("load", "File ends early")
    yield "invalid", ["inspect", str(out / "invalid.ply")], ("load", "Non-finite value")
    for i, camera in enumerate(("NaN 0 0", "0 -91 0", "0 0 inf", "0 0 13", "361 0 0", "A 0 0")):
        yield f"camera-{i}", render("bad.png", camera), ("camera", "camera")
    for i, size in enumerate(("0 1", "1 -1", "8193 1", "8192 8192", "4294967296 2")):
        yield f"size-{i}", render("bad.png", size=size), ("size", "dimension" if i in (1, 4) else "size")
    yield "extra", ["inspect", model, "extra"], ("usage", "inspect INPUT")
    yield "missing-dir", render("missing/out.png"), ("render", "No such file")
    yield "format", render("bad.jpg"), ("render", ".png extension")
    yield "existing", render("180.png"), ("render", "File exists")
    yield "directory", render("folder.png"), ("render", "File exists")
    yield "link", render("link.png"), ("render", "File exists")


def diagnostic(raw, trace, status, args, error):
    require(type(status) is int and status == int(error is not None), "CLI exit mismatch")
    value = json.loads(raw)
    # Canonical one-line JSON rejects duplicates, trailing text, bool-as-int and extra fields.
    require(isinstance(value, dict) and raw == canonical(value), "noncanonical CLI stdout")
    if error:
        code, fragment = error
        message = value.get("message")
        require(isinstance(message, str) and fragment in message, "wrong diagnostic")
        if code in ("render", "load"):
            path = args[-1] if code == "render" else args[1]
            require(message.startswith(path + ": "), "wrong error path")
        expected = dict(schema=1, status="error", code=code, message=message)
    else:
        maxima = [0.75, 0.3499999940395355, 0.25]
        expected = dict(schema=1, command=args[0], input=args[1], status="ok", points=5,
                        bounds=dict(min=[-v for v in maxima], max=maxima),
                        metadata=dict(asset=1, bytes=280, data=0, topology=0,
                                      name="studio.ply", sh_count=1))
        if args[0] == "render":
            expected.update(camera=list(map(float, args[3:6])),
                            image=dict(format="png", path=args[-1], width=537, height=295))
    require(raw == canonical(expected), "CLI schema, scene, camera or output mismatch")
    if error and error[0] in ("camera", "size", "usage"):
        require(trace == "", "unexpected GPU work")
        return
    uploaded = not error or error[0] == "render"
    exported = args[0] == "render" and (not error or error[1] == "File exists")
    prefixes = ["init registered GPU ", "adapter_info=", "import Burn/CubeCL ", "device=Wgpu(",
                "compute begin ", "compute complete 11^2=121 readback=4 ", "viewport input ",
                "viewport create ", "viewport write fragment=chart ", "render begin ",
                "render submit=", "render complete "]
    if uploaded:
        check_upload(trace)
        prefixes.extend(["model field="] * 3)
    prefixes.append("viewport retire target=")
    if exported:
        prefixes.extend(["viewport create ", "viewport input binding=0 offset=0 bytes=180 ",
                         "model attachment visible=true ", "viewport retire target="])
    lines = trace.splitlines()
    require(trace.endswith("\n") and trace.count("backend: Metal") == 1
            and len(lines) == len(prefixes)
            and all(line.startswith(prefix) for line, prefix in zip(lines, prefixes)),
            "incomplete or unexpected CLI Metal trace")
    if exported:
        require("size: (537, 295, 1)" in lines[-2] and "COPY_SRC" in lines[-2],
                "wrong export attachment")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def capture(out, name, command, **environment):
    env = dict(os.environ, **environment)
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as child:
        try:
            raw, trace = child.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            raise
    (out / f"{name}.stdout").write_bytes(raw)
    (out / f"{name}.stderr").write_bytes(trace)
    record = dict(name=name, argv=list(map(str, command)), pid=child.pid, exit=child.returncode,
                  stdout=sha256(raw).hexdigest(), stderr=sha256(trace).hexdigest())
    with (out / "processes.jsonl").open("a") as log:
        log.write(canonical(record))
    return (raw.decode(), trace.decode(), child.returncode), record


def snapshot(directory, exclude=None):
    values = {}
    for p in directory.iterdir():
        if p == exclude:
            continue
        if p.is_symlink():
            values[p.name] = ("link", os.readlink(p))
        elif p.is_dir():
            values[p.name] = ("directory", snapshot(p))
        else:
            values[p.name] = (p.stat().st_ino, sha256(p.read_bytes()).hexdigest())
    return values


def build(logs):
    run(logs, "admission", sys.executable, "-B", "tools/check_admission.py")
    probe = executable(ROOT / "target/admission/cargo-test.jsonl", ROOT / "target")
    # Resolve the CLI independently. Workspace-wide feature unification can hide missing backends.
    flags = ["-p", "pensieve-cli", "--offline", "--locked", "--target", TARGET]
    build_log = run(logs, "cli", "cargo", "build", *flags, "--message-format=json")
    messages = [json.loads(line) for line in build_log.read_text().splitlines() if line.startswith("{")]
    binary, = [Path(m["executable"]) for m in messages if m.get("executable")
               and m["target"]["name"] == "pensieve-cli"]
    require(binary.resolve(strict=True) == ROOT / "target" / TARGET / "debug/pensieve-cli", "wrong CLI")
    tree = run(logs, "cli-tree", "cargo", "tree", *flags, "--edges", "normal,build",
               "--prefix", "none").read_text()
    names = {line.split()[0] for line in tree.splitlines() if line.strip()}
    require({"pensieve-cli", "pensieve-application", "pensieve-brush"} <= names
            and not names.intersection({"egui", "egui-wgpu", "eframe", "winit", "lpips", "brush-train"}),
            "unexpected headless dependencies")
    graph = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--offline", "--format-version", "1"], cwd=ROOT))
    cli, = [p for p in graph["packages"] if p["name"] == "pensieve-cli"]
    require({d["name"] for d in cli["dependencies"]} == {"pensieve-application", "serde_json"},
            "CLI must call application")
    brush, = [Path(p["manifest_path"]).parents[2] for p in graph["packages"] if p["name"] == "brush-serde"]
    probes = signatures(verify_payload((brush / WEIGHT).read_bytes()))
    with (logs / "binaries.sha256").open("x") as f:
        for path in (probe, binary):
            _, digest, _ = scan_file(path, probes, "headless", executable=True)
            print(digest, path, file=f)
    return probe, binary


def main():
    require(len(sys.argv) == 1, "fresh captures only")
    nonce = secrets.token_hex(16)
    out = ROOT / "target/117" / f"headless-{nonce}"
    logs = out / "logs"
    logs.mkdir(parents=True)
    print(out, flush=True)
    probe, cli = build(logs)
    studio, first = capture(logs, "studio", [probe], PENSIEVE_METAL="reference", PENSIEVE_REFERENCE_RUN=nonce)
    desktop(*studio, nonce, first["pid"])
    model = (out / "studio.ply").read_bytes()
    require(sha256(model).hexdigest() == PLY, "wrong Studio fixture")
    (out / "broken.ply").write_bytes(model[:-1])
    (out / "invalid.ply").write_bytes(model[:-280] + bytes.fromhex("0000c07f") + model[-276:])
    (out / "folder.png").mkdir()
    (out / "link.png").symlink_to("studio.ply")
    records, evidence, metrics = [first], {}, []
    # Exclude only our logs from the before/after file inventory.
    for name, args, error in cases(out):
        before = snapshot(out, logs)
        result, record = capture(logs, name, [cli, *args])
        records.append(record)
        diagnostic(*result, args, error)
        evidence[name] = (*result, args, error)
        after = snapshot(out, logs)
        if not error and args[0] == "render":
            yaw = int(args[3])
            path = Path(args[-1])
            require(path.name not in before and path.is_file() and not path.is_symlink(), "missing fresh PNG")
            after.pop(path.name)
            raw = (out / f"studio.{yaw}.rgba").read_bytes()
            png = path.read_bytes()
            worst = compare(yaw, raw, png)
            metrics.append(dict(yaw=yaw, points=5, size=SIZE, pixels=SIZE[0]*SIZE[1],
                                max_abs=worst, tolerance=2, sha256=sha256(png).hexdigest()))
        require(before == after, f"{name} changed existing files or left partial output")
    from test_recheck_headless import controls
    controls(logs, studio, nonce, first["pid"], evidence,
             (out / "studio.0.rgba").read_bytes(), (out / "0.png").read_bytes())
    require((logs / "processes.jsonl").read_text() == "".join(map(canonical, records)), "process log mismatch")
    for record in records:
        for channel in ("stdout", "stderr"):
            data = (logs / f"{record['name']}.{channel}").read_bytes()
            require(sha256(data).hexdigest() == record[channel], "capture changed")
    (logs / "metrics.jsonl").write_text("".join(map(canonical, metrics)))
    print(*metrics, sep="\n")
    print(f"PASS #117 Studio and {len(evidence)} CLI runs", out)


if __name__ == "__main__":
    main()
