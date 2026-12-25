"""Rebuild and replay #116 on the reviewed Apple Silicon Metal host."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile

from check_admission import ROOT
from check_deps import require
from recheck_viewport import executable, run

# The test acts on the widgets. This separate oracle derives session state from
# the user operations, without consulting the inspector or the sampled request.
ACTIONS = ("amber blue -4 jade 1 gold 3 2 -2 3 4 5 6 -1 1 3 4 5 6 -1 2 -2 "
           "5 4 3 -1 5 6 -1 4 3 zoom broken invalid missing").split()
MODELS = ["amber", "blue", "jade", "gold"]
ERRORS = {
    "broken": "Invalid PLY. File ends early (f_dc_2, byte 633)",
    "invalid": "Invalid PLY. Non-finite value (f_dc_2, byte 633)",
    "missing": "Cannot read PLY file. No such file or directory (os error 2)",
}
# Reviewed 600x480 RGBA8 composites on M5 Max, keyed by asset and camera
# distance. #114 separately compares projection against its analytic reference.
IMAGES = {
    (0, 4.): (0, "a31446594d9210a0b55cc8c6af7691f5d3e5a96c4aacc45e31269e786d3de3ef"),
    (1, 4.): (27265, "d7fe2ed68f3046ea9e5f055c428f7ad2061b2c03b93ad14182d6d405bda8a4cd"),
    (2, 4.): (23273, "6c299cff0b5190d10dfd2d426331f295dd577341cf4862dbd502689ab9aa3865"),
    (3, 4.): (21513, "68c4157469546950c78c522fa28e082b4b0f818458042a531bd302dcb3bf172c"),
    (4, 4.): (33530, "49a9364bfc4f56ee60855415982577e5ec83c86036aac68e350e0fea98e772e2"),
    (1, 2.): (112040, "14b542a74f8b978bb3fbbb10f9d240775e897709560d1ce5c15e8b0ce1e6bea5"),
}


def expected():
    names = ["Models", "Imports"]
    parents = [0, 1]
    local = [True, True]
    selected, preview, distance = 2, None, 4.
    previous, frame, completed = None, 0, 0
    for step, action in enumerate(ACTIONS):
        if action in MODELS:
            names.append(action + ".ply")
            parents.append(selected if selected <= 2 else parents[selected-1])
            local.append(True)
            selected = preview = len(names)
        elif action == "zoom":
            distance /= 2
        elif action.startswith("-"):
            i = -int(action) - 1
            local[i] = not local[i]
        elif action not in ERRORS:
            selected = int(action)
            if selected > 2:
                preview = selected
        effective = []
        for on, parent in zip(local, parents, strict=True):
            effective.append(on and (not parent or effective[parent-1]))
        asset = preview - 2 if effective[preview-1] else 0
        changed = previous != (asset, distance)
        previous = asset, distance
        frame += int(changed)
        completed += 2 if changed and action != "zoom" else 3
        name = names[selected-1]
        label = ["Hidden", "Visible"]
        props = ["Properties", f"Node #{selected}", "Type  " + ("Group" if selected <= 2 else "Model"),
                 "Name  " + name, "Local  " + label[local[selected-1]],
                 "Effective  " + label[effective[selected-1]]]
        if selected > 2:
            points = 8 - selected
            props += [f"Asset #{selected-2}", "Source  " + name, f"Points  {points}",
                      "SH coefficients  1", f"Parameters  {56*points} B", "Version  0 / 0"]
        status = (f"{action}.ply — {ERRORS[action]}" if action in ERRORS
                  else f"Loaded asset {len(names)-2}")
        lit, digest = IMAGES[previous]
        yield [action, step, selected, preview, parents.copy(), local.copy(), effective, props,
               status, asset, frame, distance, lit, completed], digest, changed


def check_rows(raw, nonce, pid):
    rows = [json.loads(line) for line in raw.splitlines()]
    want = [["start", nonce, pid], *(row for row, _, _ in expected()), ["finish", nonce, 106, 88]]
    require(len(rows) == len(want), "missing, duplicate or extra rows")
    for i, (actual, reference) in enumerate(zip(rows, want, strict=True)):
        # Python's ordinary equality equates True, 1 and 1.0.
        require(json.dumps(actual, allow_nan=False) == json.dumps(reference), f"wrong UI record {i}")


def check_image(step, data, digest):
    require(len(data) == 600*480*4 and sha256(data).hexdigest() == digest, f"wrong RGBA frame {step}")


def check_trace(trace, nonce):
    require(len(re.findall(r"^adapter=AdapterInfo .*backend: Metal,", trace, re.M)) == 1 and "panicked" not in trace, "Metal run failed")
    owners = re.findall(r"^trusted request (binding=0x[0-9a-f]+ instance=[0-9a-f]+ adapter=[0-9a-f]+ "
                        r"device=[0-9a-f]+ queue=[0-9a-f]+)$", trace, re.M)
    require(len(owners) == 1, "missing device owner")
    owner = owners[0]
    submit = "wgpu_event=Queue::submit returned submit index "
    dispatch = "wgpu_event=ComputePass::dispatch [1, 1, 1]"
    draw = "wgpu_event=RenderPass::draw "
    selected = ("scene ", "wgpu_event=ComputePass::dispatch", draw, "render submit",
                "viewport submitted", "viewport read", "ui paint", "ui complete", "egui unregister")
    events, indices = [], []
    for line in trace.splitlines():
        if line.startswith(submit):
            index = line[len(submit):]
            require(re.fullmatch("[1-9][0-9]*", index) and
                    (not indices or indices[-1] < int(index) < 2**64), "invalid submission order")
            indices.append(int(index))
        if line.startswith("render submit"):
            require(indices and line == f"render submit=SubmissionIndex {{ index: {indices[-1]} }}",
                    "producer and queue disagree")
        if line.startswith(selected):
            events.append(line)
    require(len(indices) == trace.count("wgpu_event=Queue::submit\n"), "missing queue evidence")
    submits = [event.split("=", 1)[1] for event in events if event.startswith("render submit=")]
    require(len(submits) == len(set(submits)) == 19, "expected startup and 18 distinct frames")
    want = [dispatch, draw + "3 1 0 0", "render submit=" + submits[0]]

    def sample(image):
        return [f"ui {stage} image=User({image}) {owner}" for stage in ("paint", "complete")]

    image = 0
    for row, _, changed in expected():
        action, step = row[:2]
        asset, frame, _, _, completed = row[9:]
        want.append(f"scene begin {nonce} {step} {action}")
        if action in MODELS:
            want.extend(sample(image))
        if changed:
            if asset:
                want.extend([dispatch, draw + f"6 {6-asset} 0 0"])
            slot = (frame-1) % 2
            target = f"generation=1 slot={slot} frame={frame}"
            want.extend(["render submit=" + submits[frame],
                         f"viewport submitted {target} index={submits[frame]}"])
            if action == "zoom":
                want.extend(sample(image))
            want.append("viewport read " + target)
            image = slot + 1
        count = 3 - int(changed) - int(action in MODELS)
        want.extend(sample(image) * count)
        want.append(f"scene end {nonce} {step} {frame} {completed}")
    want.append("egui unregister image=User(0) completed=88 size=(3, 5, 1)")
    require(events == want, "unordered or missing Metal draws, frame reads or UI completions")


def capture(out, probe):
    nonce = secrets.token_hex(16)
    frames = ROOT / "target" / ("scene-" + nonce)
    require(not frames.exists(), "stale frame directory")
    # No log-only success path. Bind both channels to this child and a fresh
    # directory created by the probe itself, even when previous builds exist.
    env = dict(os.environ, PENSIEVE_METAL="scene", PENSIEVE_SCENE_RUN=nonce)
    with subprocess.Popen([probe], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=env, text=True) as child:
        try:
            raw, trace = child.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            raise
    (out / "scene.jsonl").write_text(raw)
    (out / "metal.log").write_text(trace)
    require(child.returncode == 0, f"Metal probe exited {child.returncode}")
    require(frames.is_dir() and not frames.is_symlink(), "probe did not write frames")
    frames = frames.rename(out / "frames")
    check_rows(raw, nonce, child.pid)
    check_trace(trace, nonce)
    require(len(list(frames.glob("*.rgba"))) == len(ACTIONS), "wrong frame count")
    for row, digest, _ in expected():
        path = frames / f"{row[1]}.rgba"
        require(path.is_file() and not path.is_symlink(), f"missing {path}")
        check_image(row[1], path.read_bytes(), digest)
    return raw, trace, nonce, child.pid


def main():
    require(len(sys.argv) == 1, "run without arguments")
    (ROOT / "target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="scene-replay-", dir=ROOT / "target"))
    print(out, flush=True)
    run(out, "admission", sys.executable, "-B", "tools/check_admission.py",
        "--purpose", "internal", "--sample", "mock-11")
    probe = executable(ROOT / "target/admission/cargo-test.jsonl", ROOT / "target")
    with probe.open("rb") as src:
        digest = file_digest(src, "sha256").hexdigest()
    (out / "probe.sha256").write_text(f"{digest}  {probe.relative_to(ROOT)}\n")
    raw, trace, nonce, pid = capture(out, probe)
    from test_recheck_scene import controls
    controls(out, raw, trace, nonce, pid)
    print("PASS #116 35 UI steps, 18 frames, 88 UI completions", out)


if __name__ == "__main__":
    main()
