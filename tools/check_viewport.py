"""Cross-check the #114 Studio Metal trace against the pinned #100 ABI."""
import json
from pathlib import Path
import re
import sys

from check_deps import require
from check_texture_transfers import one, ordered, raw
from check_zero_copy import BUFFER, GROUP, OWNER, TEXTURE, VIEW, number, process


def hits(block, name):
    lines = re.findall(rf"^hit {name} (.*)$", block, re.M)
    require(len(lines) == block.count("hit " + name + " "), f"split {name}")
    return [tuple(map(int, line.split())) for line in lines]


def inspect(log):
    # wgpu-core elides the second consecutive identical font binding on
    # the toolbar and black background. Require precisely these six repeats.
    run = process(log, redundant_binds=6)
    require("PASS viewport " in run and "PASS startup early" in run and
            "Apple M5 Max" in run and "backend: Metal" in run, "wrong host or incomplete run")
    prefix, *steps = run.split("step begin ")
    require(len(steps) == 6 and run.count("step end ") == 6, "incomplete sequence")
    require(len(hits(run, "adapter_request_device")) == 1, "multiple devices")
    owner = one(rf"init registered GPU ({OWNER})", prefix)
    require(one(rf"import Burn/CubeCL ({OWNER})", prefix) == owner and
            set(re.findall(OWNER, run)) == {owner}, "inconsistent ownership")
    devices = {v[0] for name in ("device_create_texture", "device_create_buffer", "device_poll")
               for v in hits(run, name)}
    queues = {v[0] for name in ("queue_submit", "queue_write_buffer", "queue_write_texture",
                               "queue_validate_write_buffer", "queue_write_staging_buffer")
              for v in hits(run, name)}
    require(len(devices) == len(queues) == 1, "device or queue changed")
    require(run.count("hit buffer_map_async ") == 1 and
            len(hits(prefix, "buffer_map_async")) == 1 and
            len(hits(run, "command_encoder_copy_buffer_to_buffer")) == 1 and
            hits(prefix, "command_encoder_copy_buffer_to_buffer")[0][-1] == 4,
            "unexpected map or buffer transfer")
    require(not hits(run, "command_encoder_copy_texture_to_buffer") and
            not hits(run, "command_encoder_copy_buffer_to_texture"), "texture staging")
    model = []
    for i, size in enumerate((200, 60, 20)):
        start, resource = one(rf"model field={i} offset=(\d+) bytes={size} buffer=.*?id: ({BUFFER}).*", prefix)
        model.append((number(resource), int(start), size))
    uploads = [row[1:] for row in hits(prefix, "queue_write_buffer")]
    require(uploads[3:6] == model and len(uploads) == 7 and uploads[-1][-1] == 20,
            "missing initial upload or unexpected setup")
    require(len({r for r, _, _ in model}) == 3, "aliased parameters")
    ui = [number(one(rf'wgpu_event=Device::create_buffer\("egui_{label}_buffer".*\) -> ({BUFFER})',
                     prefix)) for label in ("uniform", "vertex", "index")]
    require(set(ui).isdisjoint(r for r, _, _ in model), "UI/model overlap")
    # A texture write must target the known, separately-created font atlas.
    font = one(r'wgpu_event=Device::create_texture\(.*"egui_texid_Managed\(0\)".*', prefix)
    font_id = hits(prefix.split(font)[1], "texture_create_view")[0][0]
    for _, tex, size, w, h, layers in hits(run, "queue_write_texture"):
        require(tex == font_id and size == w*h*4 and layers == 1 and h <= 32, "non-font texture upload")
    views = {}
    records = re.findall(rf"^wgpu_event=Texture::create_view\(({TEXTURE})\) -> ({VIEW})$", run, re.M)
    for (tex,), (parent, view) in zip(hits(run, "texture_create_view"), records, strict=True):
        require(number(parent) == tex and view not in views, "wrong parent or duplicate view")
        views[view] = parent
    pairs = {}
    for gen, slot, view, tex in re.findall(
            rf"^viewport pair generation=(\d+) slot=(\d+) view=.*?id: ({VIEW}).*?id: ({TEXTURE}).*"
            r"TextureUsages\(TEXTURE_BINDING \| RENDER_ATTACHMENT\).*", run, re.M):
        require(views[view] == tex, "wrong pair")
        pairs[int(gen), int(slot)] = (view, tex)
    require(len(pairs) == len({t for _, t in pairs.values()}) == 4 and
            all(number(tex) != font_id for _, tex in pairs.values()), "missing independent slots")
    require(len(hits(run, "queue_write_texture")) == 3, "unexpected font writes")
    groups = {}
    bindings = re.findall(r"^hit device_create_bind_group \d+ (\d+) (.*)$", run, re.M)
    names = re.findall(rf"^wgpu_event=Device::create_bind_group -> ({GROUP})$", run, re.M)
    for (count, fields), group in zip(bindings, names, strict=True):
        entries = [tuple(map(int, f.split(":"))) for f in fields.split()]
        require(len(entries) == int(count) and number(group) not in groups, "duplicate group")
        groups[number(group)] = entries
    font_group, = [g for g, entries in groups.items() if entries[0][1] == 4
                   and number(views[raw("TextureView", entries[0][2])]) == font_id]
    registered = {}
    for image, group, view, tex in re.findall(
            rf"^viewport registered image=User\((\d+)\).*?id: ({GROUP}).*?id: ({VIEW}).*?id: ({TEXTURE}).*$",
            run, re.M):
        entries = groups[number(group)]
        require(views[view] == tex and entries[0] == (0, 4, number(view), 0, 0) and
                entries[1][:2] == (1, 2), "egui registration mismatch")
        registered[int(image)] = (number(group), view, tex)
    require(len(registered) == run.count("hit register_native_texture_with_sampler_options") == 4,
            "registration count")
    rows = []
    for step, block in enumerate(steps):
        fid, gen, slot, image = [(1, 1, 0, 1), (2, 1, 1, 2), (3, 1, 0, 1),
                                 (4, 2, 0, 3), (4, 2, 0, 3), (4, 2, 0, 3)][step]
        require(block.startswith(f"{step}\n"), "step order")
        end = f"step end {step} frame={fid} generation={gen} slot={slot} "
        require(end in block, "wrong reader")
        view, tex = pairs[gen, slot]
        group, sampled, parent = registered[image]
        require((sampled, parent) == (view, tex), "different UI texture")
        renders = [v for count, v in hits(block, "command_encoder_begin_render_pass") if count == 1]
        screens = re.findall(rf"^screen view=.*?id: ({VIEW}).*?id: ({TEXTURE}).*", block, re.M)
        require(len(screens) == (2 if step < 4 else 1) and
                all(views[v] == t and t != tex for v, t in screens), "bad UI attachment")
        require(len(renders) == block.count("hit command_encoder_begin_render_pass "), "unexpected pass")
        require(renders == ([number(view)] if step < 4 else []) + [number(v) for v, _ in screens],
                "wrong render target")
        if step < 4:
            actual = one(rf"model attachment visible=(true|false) native=.*?id: ({VIEW}).*?id: ({TEXTURE}).*", block)
            require(actual == (str(step != 1).lower(), view, tex), "incorrect visibility or attachment")
            ordered(block, f"hit command_encoder_begin_render_pass 1 {number(view)}\n",
                    "model attachment ", "hit queue_submit ", "viewport submitted ",
                    f"viewport notify generation={gen} event=Render({slot}, {fid})",
                    f"viewport read generation={gen} slot={slot} frame={fid}")
        draws = hits(block, "render_pass_draw")
        computes = hits(block, "compute_pass_set_bind_group")
        expected = step in (0, 2, 3)
        require(draws == ([(6, 5, 0, 0)] if expected else []) and len(computes) == int(expected)
                and hits(block, "compute_pass_dispatch_workgroups") == ([(1, 1, 1)] if expected else []),
                "projection/footprint draw count")
        allowed = []
        if expected:
            compute = groups[computes[0][1]]
            require(len(compute) == 8 and [e[2:] for e in compute[:3]] == model and
                    all(e[:2] == (i, 0) for i, e in enumerate(compute)) and
                    compute[6][-1] == 180 and compute[7][-1] == 368, "projection slices changed")
            fragment = hits(block, "render_pass_set_bind_group")[0][1]
            require(groups[fragment] == [(0, *compute[6][1:])], "draw not using Brush projection")
            ordered(block, "hit compute_pass_dispatch_workgroups ", "hit queue_submit ",
                    f"hit command_encoder_begin_render_pass 1 {number(view)}\n",
                    f"hit render_pass_set_bind_group 0 {fragment} 0\n", "hit render_pass_draw 6 5 0 0")
            if step != 2:
                allowed.append(compute[7][2:])
        if step == 3:
            allowed.append((ui[0], 0, 16))
        writes = [r[1:] for r in hits(block, "queue_write_buffer")]
        repeated = [w for w in writes if w in model]
        require((not repeated or repeated == model) and [w for w in writes if w not in model] == allowed, "unaccounted buffer write")
        staged = hits(block, "queue_validate_write_buffer")
        require([r[:3] for r in staged] == hits(block, "queue_write_staging_buffer") and
                [r[1] for r in staged] == [ui[2], ui[1]]*len(screens) and
                all(offset == 0 and 0 < size < 65536 for _, _, offset, size in staged), "unknown staging")
        # In this pinned renderer, the second font bind before the black
        # background is redundant. The user mesh must draw exactly six indices.
        ui_pass = block.rsplit("hit command_encoder_begin_render_pass ", 1)[1]
        require(hits(ui_pass, "render_pass_set_bind_group")[1:] ==
                [(1, font_group, 0)]*2 + [(1, group, 0)] + [(1, font_group, 0)]*(step == 4),
                "wrong UI bindings")
        ordered(ui_pass, f"hit render_pass_set_bind_group 1 {group} 0\nhit render_pass_draw_indexed 6 1 0 0 0",
                f"ui paint image=User({image})", f"egui_user_image_{image}",
                "hit queue_submit ", f"ui complete image=User({image})", end)
        copies = hits(block, "command_encoder_copy_texture_to_texture")
        require(all(step == 3 and src == number(screens[-1][1]) and dst != src and
                    (w, h, layers) == (537, 391, 1) for src, dst, w, h, layers in copies), "unknown transfer")
        submits = [int(i) for i in re.findall(r"^wgpu_event=Queue::submit returned submit index (\d+)$", block, re.M)]
        require(len(submits) == len(screens) + int(expected) + int(step < 4), "unexpected submission")
        if step < 4:
            require(f"frame={fid} index=SubmissionIndex {{ index: {submits[int(expected)]} }}" in block,
                    "render submission mismatch")
        rows.append(dict(submits=submits, step=step, frame=fid, generation=gen, slot=slot, attachment=view,
                         texture=tex, sample_view=sampled, sample_texture=parent, ui_group=group,
                         model=model, reupload_bytes=sum(n for _, _, n in repeated),
                         relay_bytes=sum(4*w*h for _, _, w, h, _ in copies)))
    require(not hits(prefix, "command_encoder_copy_texture_to_texture"), "setup transfer")
    return rows


def main(out):
    for case in ("capture", "relay", "reupload"):
        log = (out / f"{case}.log").read_text()
        rows = inspect(log)
        expected = [280, 0, 280, 280, 0, 0] if case == "reupload" else [0]*6
        require([r["reupload_bytes"] for r in rows] == expected, f"{case}: model reupload")
        total = sum(r["relay_bytes"] for r in rows)
        require(total == (537*391*4 if case == "relay" else 0), f"{case}: full-frame relay")
        (out / f"{case}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"PASS {case} samples=6 relay_bytes={total} reupload_bytes={expected}")
        if case == "capture":
            for marker in ("hit render_pass_draw_indexed 6 1 0 0 0", "viewport registered image=User(1)",
                           "viewport read generation=1 slot=0 frame=1", "ui complete image=User(2)",
                           "hit compute_pass_dispatch_workgroups 1 1 1", "step end 4"):
                require(marker in log, marker)
                try:
                    inspect(log.replace(marker, "deleted", 1))
                except (ValueError, KeyError, IndexError):
                    continue
                raise ValueError("accepted damaged evidence: " + marker)
            print("PASS rejected six missing draw/registration/read/completion/dispatch/step controls")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
