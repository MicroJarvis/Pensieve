"""Replay each capture independently. Exercise the verifier without relying on file digests."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
from check_deps import require
from check_zero_copy import BUFFER, check_ui_write, number, verify

CASES = {"direct": None, "texture": "texture_copy", "buffer": "buffer_relay",
         "cpu": "cpu_roundtrip", "write": "queue_write_texture",
         "reupload": "model_reupload", "device": "second_device"}


def mutations(log):
    prefix, body = log.split("\nproduce frame=1\n")
    prefix += "\nproduce frame=1\n"
    for name, pattern, replacement in [
        ("attachment", r"hit command_encoder_begin_render_pass 1 \d+", "hit command_encoder_begin_render_pass 1 999"),
        ("parent", r"hit texture_create_view \d+", "hit texture_create_view 999"),
        ("model ID", r"(frame=1 model=.*?BufferId\()\d+", r"\g<1>999"),
        ("projected slice", r"viewport input binding=1 offset=\d+", "viewport input binding=1 offset=4"),
        ("compute group", r"hit compute_pass_set_bind_group 0 \d+", "hit compute_pass_set_bind_group 0 888"),
        ("UI group", r"hit render_pass_set_bind_group 1 \d+", "hit render_pass_set_bind_group 1 777"),
        ("UI resource", r"0:4:\d+:0:0", "0:4:777:0:0"),
        ("texture format", "Rgba8Unorm", "Bgra8Unorm"),
        ("view usage", r"usage: Some\(TextureUsages\(TEXTURE_BINDING", "usage: Some(TextureUsages(COPY_SRC"),
        ("completion device", r"(render complete .*?device=)[0-9a-f]+", r"\g<1>dead"),
        ("dispatch total", r"dispatches=1 ", "dispatches=2 "),
        ("terminal dispatch", r"(status=QueueEmpty dispatches=)\d+", r"\g<1>0"),
        ("terminal device poll", r"hit device_poll \d+\nwgpu_event=Device::poll Poll", "hit device_poll 123\nwgpu_event=Device::poll Poll"),
        ("diagnostic alias", r"(copy_texture_to_buffer TextureId\()\d+", r"\g<1>999"),
        ("missing submit", r"hit queue_submit .*\n", ""),
        ("staging size", r"(hit queue_validate_write_buffer .* )24", r"\g<1>28"),
        ("lost reuse", r"viewport unregister image=User\(1\)\n", ""),
        ("generation", r"viewport encode generation=2", "viewport encode generation=1"),
        ("poll", r"Device::poll Wait .*", "Device::poll Poll"),
        ("tail", "status=QueueEmpty", "status=Poll"),
        ("missing release", r"viewport notify generation=2 event=Release.*\n", ""),
        ("missing API", r"wgpu_event=RenderPass::draw .*\n", ""),
        ("missing breakpoint", r"hit device_create_bind_group .*\n", ""),
        ("forged hit summary", r"resolved = 1, hit count = \d+", "resolved = 1, hit count = 9999"),
        ("swap", r"(hit render_pass_set_bind_group 0 .*\n)(hit render_pass_draw .*\n)", r"\2\1"),
        ("diagnostic destination", r"(copy_texture_to_buffer TextureId.*?BufferId\()\d+", r"\g<1>999"),
        ("diagnostic index", r"verified frame=1 submit=\d+", "verified frame=1 submit=0"),
        ("late upload", "drained status=", "wgpu_event=Queue::write_texture\ndrained status="),
        ("between frames", "produce frame=2", "wgpu_event=Queue::write_buffer\nproduce frame=2"),
        ("missing pixel", r"pixel frame=1 .*\n", ""),
        ("colluding pixels", r"(pixel frame=1 x=0 y=0 ).*", r"\1expected=[9, 9, 9, 9] actual=[9, 9, 9, 9] abs=[0, 0, 0, 0]"),
    ]:
        changed = re.sub(pattern, replacement, body, count=1)
        require(body != changed, f"mutation missed {name}")
        yield name, prefix + changed
    yield "truncated", log.partition("drained status=")[0]
    yield "reference", log.replace("reference size=UVec2(17, 13)", "reference size=UVec2(18, 13)", 1)
    # Move a *pair* without changing either debugger total or API count.
    pair = re.search(r"hit queue_write_buffer .*\nwgpu_event=Queue::write_buffer\n", body)[0]
    rest = body.replace(pair, "", 1)
    yield "move before ready", prefix.replace("ready case=", pair + "ready case=") + rest
    yield "move after drain", prefix + rest.replace("test training::probe::evidence", pair + "test training::probe::evidence")
    # Falsify both summary numbers to match a deletion. The frame grammar must still catch it.
    forged, count = re.subn(r"(::render_pass_draw(?:'| at).*hit count = )6\b", r"\g<1>5", body)
    require(count == 2, "missing draw count control")
    yield "colluding totals", prefix + forged.replace("hit render_pass_draw 3 1 0 0\n", "", 1).replace(
        "wgpu_event=RenderPass::draw 3 1 0 0\n", "", 1)


def ui_alias(log, role, target):
    """Keep creation IDs unique and redirect the complete UI event chain."""
    label = rf'wgpu_event=Device::create_buffer\("egui_{role}_buffer".*?\) -> '
    source, = re.findall(label + f"({BUFFER})", log)
    anonymous = 'wgpu_event=Device::create_buffer("") -> '
    require(log.count(anonymous + target) == 1, "missing resident creation")
    changed = log.replace(anonymous + target, anonymous + source)
    changed = re.sub(label + re.escape(source), lambda m: m[0].replace(source, target), changed)
    if role == "uniform":
        pattern = r"^(hit (?:device_create_bind_group \d+ 1 0:0:|queue_write_buffer \d+ ))"
        expected = 3  # one binding and two writes
    else:
        pattern = r"^(hit queue_(?:validate_write_buffer|write_staging_buffer) \d+ )"
        expected = 8  # validate and stage for each sampled frame
    changed, count = re.subn(pattern + str(number(source)) + r"\b", rf"\g<1>{number(target)}", changed, flags=re.M)
    require(count == expected, f"incomplete {role} alias")
    return changed


def overlap_controls(log, model, path):
    for role, slot in [("uniform", 2), ("uniform", 0), ("index", 0), ("vertex", 2)]:
        target, offset, length = model[slot]
        require(offset == 0, "unexpected resident offset")
        path.write_text(ui_alias(log, role, target))
        cli(path, 2, f"frame_id=1 resource_id={target} UI/model overlap")
        print("insufficient", role, target, "resident bytes", length)

    resource = "BufferId(7,2)"
    slices = [(resource, 96, 16)]
    for size in (16, 24, 80):
        check_ui_write(1, (resource, 112, size), slices)
        check_ui_write(1, ("BufferId(7,1)", 96, size), slices)
        check_ui_write(1, (resource, 96 - size, size), slices)
        for offset in (100 - size, 108):
            try:
                check_ui_write(1, (resource, offset, size), slices)
            except ValueError:
                continue
            raise ValueError("accepted partial UI overlap")
    print("OK: UI interval boundaries and buffer generations")


def cli(path, expected, reason=""):
    result = subprocess.run([sys.executable, "-B", TOOLS / "check_zero_copy.py", path],
                            text=True, capture_output=True)
    require(result.returncode == expected, f"expected exit {expected}, got {result.returncode}: {result.stderr}")
    if expected == 2:
        require(not result.stdout and json.loads(result.stderr)["result"] == "insufficient", "partial pass")
    require(reason in result.stderr, f"missing diagnostic {reason}")
    return [json.loads(s) for s in result.stdout.splitlines()]


def suite(directory):
    for case, violation in CASES.items():
        path = directory / f"{case}.log"
        log = path.read_text()
        rows = cli(path, int(bool(violation)))
        require(len(rows) == (5 if case in ("direct", "reupload") else 1), "frame count")
        with (directory / f"{case}.jsonl").open("w") as dest:
            for row in rows:
                require(row["case"] == case and row["violation"] == violation, f"unexpected verdict {row}")
                require(row["result"] == ("reject" if violation else "pass"), "wrong status")
                require(row["bytes"] == {"texture": 1300, "buffer": 2600, "cpu": 2600,
                                         "write": 1300, "reupload": 224}.get(case, 0), "wrong transfer size")
                if case == "reupload":
                    require(row["resource_id"] == row["setup"]["model"][0][0]
                            and row["frame_id"] in range(1, 6), "wrong model diagnostic")
                print(json.dumps(row, sort_keys=True), file=dest)
                print(case, row["result"], row["frame_id"], row["resource_id"], violation, row["bytes"])
        if not violation:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                outstanding = Path(tmp) / "outstanding.log"
                outstanding.write_text(log.replace("status=QueueEmpty", "status=Poll"))
                cli(outstanding, 2)
                overlap_controls(log, rows[0]["setup"]["model"], Path(tmp) / "alias.log")
            for name, damaged in mutations(log):
                try:
                    verify(damaged)
                except ValueError as error:
                    print("insufficient", name, str(error)[:180])
                else:
                    raise ValueError(f"accepted damaged trace: {name}")
    print("OK: all captures and corruption controls")


if __name__ == "__main__":
    suite(Path(sys.argv[1]))
