"""Cross-check the #114 Studio Metal trace against the pinned #100 ABI."""
import json
from pathlib import Path
import re
import sys

from check_deps import require
from viewport_passes import check_passes
from check_texture_transfers import one, ordered, raw
from check_zero_copy import (BUFFER, GROUP, NATIVE, OWNER, SCREEN, TEXTURE, VIEW, VIEW_DESC,
                             descriptor, number, process)


def hits(block, name):
    lines = re.findall(rf"^hit {name} (.*)$", block, re.M)
    require(len(lines) == block.count("hit " + name + " "), f"split {name}")
    return [tuple(map(int, line.split())) for line in lines]


SUBMIT = "wgpu_event=Queue::submit returned submit index "
FRAMES = [(1, 1, 0, 1), (2, 1, 1, 2), (3, 1, 0, 1),
          (4, 2, 0, 3), (4, 2, 0, 3), (4, 2, 0, 3)]


def wait_for(index):
    return (f"wgpu_event=Device::poll Wait {{ submission_index: Some({index}), timeout: Some(15s) }}\n"
            f"wgpu_event=Device::maintain: waiting for submission index {index}\n")


def submissions(block):
    return [int(i) for i in re.findall(rf"^{SUBMIT}(\d+)$", block, re.M)]


def callback(queue):
    return (f"wgpu_event=Queue::on_submitted_work_done {raw('Queue', queue)}\n"
            "wgpu_event=Queue::on_submitted_work_done\n")


def check_core(run, queue):
    device = number(one(r"wgpu_event=Created Device (DeviceId\(\d+,\d+\))", run))
    for actual in re.findall(r"^wgpu_event=Queue::on_submitted_work_done (.*)$", run, re.M):
        require(actual == raw("Queue", queue), f"callback queue {actual}, expected {raw('Queue', queue)}")
    require(run.count("wgpu_event=Queue::on_submitted_work_done") == 2 * run.count(callback(queue)),
            f"callback queue or callback pair mismatch, expected {raw('Queue', queue)}")
    for line in run.splitlines():
        if not line.startswith(("hit device_", "hit queue_")):
            continue
        _, name, value, *_ = line.split()
        require(line == " ".join(line.split()) and value.isdecimal(), f"malformed {name}")
        expected = device if name.startswith("device_") else queue
        require(int(value) == expected, f"{name} owner {value}, expected {expected}")
    indices = submissions(run)
    require(len(indices) == run.count(SUBMIT) == run.count("wgpu_event=Queue::submit\n"),
            "incomplete queue submissions")
    last = 0
    for block, index in zip(run.split("hit queue_submit ")[1:], indices, strict=True):
        require(last < index < 2**64, f"invalid submit index {index} after {last}")
        require(block.startswith(f"{queue} 1\nwgpu_event=Queue::submit\n") and
                f"{SUBMIT}{index}\n" in block, f"submit index {index} not paired with command buffer")
        last = index
    for op in ("draw", "draw_indexed"):
        args = [" ".join(map(str, v)) for v in hits(run, "render_pass_" + op)]
        require(args == re.findall(rf"^wgpu_event=RenderPass::{op} (.*)$", run, re.M),
                f"core {op} arguments disagree")
    dispatch = hits(run, "compute_pass_dispatch_workgroups")
    require([str(list(d)) for d in dispatch] ==
            re.findall(r"^wgpu_event=ComputePass::dispatch (.*)$", run, re.M),
            "core dispatch arguments disagree")
    require(dispatch == [(1, 1, 1)] * 4 and
            hits(run, "render_pass_draw") == [(3, 1, 0, 0)] + [(6, 5, 0, 0)] * 3,
            "unexpected dispatch or draw dimensions")
    return device


def writes(block):
    """Join write_buffer_with validation and commit in order, within one phase."""
    pending = None
    for m in re.finditer(r"^hit queue_(write_buffer|validate_write_buffer|write_staging_buffer) (.*)$",
                         block, re.M):
        args = tuple(map(int, m[2].split()))
        if m[1] == "write_buffer":
            yield "direct", args[1:]
        elif m[1] == "validate_write_buffer":
            require(pending is None and len(args) == 4, f"unpaired staging validation {pending}")
            pending = args
        else:
            require(pending and pending[:3] == args, f"staging destination {args} differs from {pending}")
            yield "staging", pending[1:]
            pending = None
    require(pending is None, f"unpaired staging validation {pending}")


def check_writes(prefix, steps, model, queue, ui, reupload):
    # Completion fence for exactly the first three parameter writes. The next
    # 20-byte write is the separate order buffer, already inside the audit.
    # Find the first submit after the last field even if later writes flush separately.
    buffer, start, size = model[-1]
    marker = f"hit queue_write_buffer {queue} {buffer} {start} {size}\n"
    _, found, tail = prefix.partition(marker)
    indices = submissions(tail)
    require(found and indices, "missing initial model submission")
    fence = indices[0]
    require(prefix.count(wait_for(fence)) == 1, f"missing or duplicate upload completion wait {fence}")
    initial, resident = prefix.split(wait_for(fence))
    setup = list(writes(initial))
    require(len(setup) == 6 and all(kind == "direct" for kind, _ in setup)
            and [w[-1] for _, w in setup[:3]] == [4, 32, 16]
            and setup[2][1] == (ui[0], 0, 16) and [w for _, w in setup[3:]] == model,
            "unexpected setup or incomplete initial model upload")
    markers = []
    for i, (buffer, start, size) in enumerate(model):
        markers.extend([f"model field={i} offset={start} bytes={size} ",
                        f"hit queue_write_buffer {queue} {buffer} {start} {size}\n"])
    ordered(initial, *markers, f"hit queue_submit {queue} 1\n",
            f"{SUBMIT}{fence}\n", callback(queue), "hit device_poll ")

    # Do this before interpreting any write as an order, camera or egui update.
    # Steps include the gaps through the next begin marker and the final tail.
    phases = [resident, *steps]
    details, total, direct, staged, repeats = [], 0, [], [], []
    for step, block in enumerate(phases, -1):
        direct.append([])
        staged.append([])
        repeats.append([])
        for kind, write in writes(block):
            buffer, offset, size = write
            require(0 <= offset < offset + size <= 2**64 and 0 < buffer < 2**64,
                    f"invalid {kind} write {write}")
            overlaps = False
            for resource, start, length in model:
                lo, hi = max(offset, start), min(offset + size, start + length)
                if resource == buffer and lo < hi:
                    overlaps = True
                    total += hi - lo
                    where = "pre-frame" if step == -1 else f"step={step}"
                    details.append(f"{where} {kind} {raw('Buffer', buffer)} "
                                   f"write=[{offset},{offset+size}) overlap=[{lo},{hi}) bytes={hi-lo}")
            if overlaps:
                repeats[-1].append((kind, write))
            elif kind == "direct":
                direct[-1].append(write)
            else:
                staged[-1].append(write)
    control = [("direct", w) for w in model]
    expected = [control if reupload and i in (0, 2, 3) else [] for i in range(-1, 6)]
    problems = []
    if repeats != expected:
        problems.extend([f"unexpected resident model writes total={total} B", *details])
    # Report extra submissions separately, even when they flushed a write.
    setup_indices, published = submissions(initial), submissions(resident)
    if len(setup_indices) != 5 or len(published) != 1:
        problems.append(f"unexpected startup submissions: through upload={setup_indices}, "
                        f"after upload={published}, extra={published[1:]}")
    require(not problems, "\n".join(problems))
    ordered(initial, f"{SUBMIT}{setup_indices[-2]}\n", *markers)
    ordered(resident, f"{SUBMIT}{published[0]}\n", "PASS startup early lost-paint replay duplicate prepare drops=1\n")
    require(len(direct[0]) == 1 and direct[0][0][1:] == (0, 20), "unexpected pre-frame direct writes")
    for i, transfers in enumerate(staged):
        require([b for b, _, _ in transfers] == [ui[2], ui[1]] * (2 if 1 <= i <= 4 else 1)
                and all(o == 0 and 0 < n < 65536 and n % 4 == 0 for _, o, n in transfers),
                f"unexpected staging writes in phase {i}")
        require(len(transfers) == phases[i].count("wgpu_event=Queue::create_staging_buffer\n"),
                f"staging allocation count in phase {i}")
    return fence, direct[0][0], direct[1:], [sum(w[2] for _, w in row) for row in repeats[1:]]


def check_leases(run):
    # One reader at a time. Release may arrive during the next render, but
    # never before the last UI wait or after the next read or slot reuse.
    for fid, gen, slot, image in FRAMES[:4]:
        tag = f"generation={gen} slot={slot} frame={fid}"
        release = f"generation={gen} event=Release({slot}, {fid})"
        token = f"viewport notify {release}\n"
        require(run.count(token) == 1, f"missing or duplicate {token.strip()}")
        before, after = run.split(token)
        require(f"step end {5 if fid == 4 else fid-1} frame={fid} generation={gen} slot={slot} " in before,
                f"{release} before final UI completion for User({image})")
        if fid < 4:
            require(before.count("\nviewport read ") == fid, f"{release} after next read")
        if fid <= 2:
            ordered(after, f"viewport collect {release} slots=", "viewport read ")
        if fid == 1:
            ordered(after, f"viewport collect {release} slots=", "viewport encode generation=1 slot=0 frame=3 ")
        require(before.count(f"viewport read {tag}\n") == 1, f"missing or duplicate lease {tag}")
    for event, count in (("encode", 4), ("submitted", 4), ("notify", 8), ("collect", 6), ("read", 4)):
        require(run.count(f"\nviewport {event} ") == count, f"unexpected viewport {event} count")


def check_images(run, registered):
    # Count every reference to the full packed ID (index and generation),
    # including binds outside a UI pass. No later sample can stand in for one
    # missing from its own step. User(0) is the separate startup chart.
    binds = hits(run, "render_pass_set_bind_group")
    require(hits(run, "render_pass_draw_indexed").count((6, 1, 0, 0, 0)) == len(FRAMES),
            "unexpected sampled draw count")
    for image, (group, view, texture) in registered.items():
        uses = [i for i, sample in enumerate(FRAMES) if sample[3] == image]
        label = f"User({image}) {raw('BindGroup', group)}"
        bind = f"hit render_pass_set_bind_group 1 {group} 0\n"
        core = f"wgpu_event=Pass::set_bind_group 1 BindGroup with 'egui_user_image_{image}' label\n"
        count = len(uses) if image else 1
        require([b for b in binds if b[1] == group] == [(1, group, 0)] * count and
                run.count(core) == count, f"unexpected bindings for {label}")

        create = f"wgpu_event=Device::create_bind_group -> {raw('BindGroup', group)}\n"
        app = f"viewport registered image=User({image}) "
        first = f"step {uses[0]}" if image else "startup"
        require(run.count(bind) == count and run.count(app) == 1,
                f"malformed binding or registration for {label}")
        prior = run[:run.index(bind)]
        require(create in prior, f"{first} {label} bound before bind group creation")
        require(app in prior, f"{first} {label} bound before application registration")
        view_create = f"wgpu_event=Texture::create_view({texture}) -> {view}\n"
        descriptor = one(rf"hit device_create_bind_group \d+ 2 0:4:{number(view)}:0:0 1:2:\d+:0:0", run)
        creation = ["hit register_native_texture_with_sampler_options\n", descriptor + "\n", create, app]
        ordered(prior, view_create, descriptor + "\n")
        drop = f"wgpu_event=BindGroup::drop {raw('BindGroup', group)}\n"
        require(run.count(drop) == 1, f"missing or duplicate bind group drop for {label}")
        if image:
            fid, gen, slot, _ = FRAMES[uses[-1]]
            release = f"viewport notify generation={gen} event=Release({slot}, {fid})\n"
            unreg = f"viewport unregister image=User({image})\n"
            require(run.count(unreg) == 1, f"missing or duplicate unregister for {label}")
            before, after = run.split(unreg)
            require(release in before and drop in before,
                    f"unregister {label} before final release or bind group drop")
            # Constrain each LLDB and core draw to its own step, even when
            # two redraws share the same read lease after resize.
            timeline = []
            for step in uses:
                timeline.append(f"step begin {step}\n")
                if step == uses[0]:
                    timeline.append(f"viewport read generation={gen} slot={slot} frame={FRAMES[step][0]}\n")
                    timeline.extend(creation)
                timeline.extend([bind + "hit render_pass_draw_indexed 6 1 0 0 0\n", core,
                                 "wgpu_event=RenderPass::draw_indexed 6 1 0 0 0\n",
                                 f"step end {step} frame={FRAMES[step][0]} "])
            ordered(before, *timeline, release, drop)
        else:
            unreg = "egui unregister image=User(0) "
            before, after = run.split(unreg)
            ordered(before, *creation, bind, "hit render_pass_draw_indexed 30 1 0 0 0\n",
                    core, "wgpu_event=RenderPass::draw_indexed 30 1 0 0 0\n", "step end 5 ", drop)
        retire = one(rf"viewport retire target=.*?id: {re.escape(texture)}, .*", run)
        final = [f"wgpu_event=TextureView::drop {view}\n", f"wgpu_event=Texture::destroy {texture}\n",
                 f"wgpu_event=Texture::drop {texture}\n"]
        require(all(run.count(event) == 1 for event in final), f"missing or duplicate retirement for {label}")
        ordered(after, retire, *final)
    require(run.count("\nviewport unregister ") == 3, "unexpected unregister")


def check_formats(run):
    # This fixture uses one chart, two generations of RGBA slots and
    # independent black UI attachments. Match both core and native descriptors.
    for line in run.splitlines():
        if line.startswith("viewport create "):
            require(f"desc={VIEW_DESC} native=" in line, "viewport view format or usage")
        if line.startswith("wgpu_event=Device::create_texture("):
            require("dimension: D2, format: Rgba8Unorm, " in line, "core texture format")
        if "descriptor: TextureDescriptor {" in line:
            require("dimension: D2, format: Rgba8Unorm, " in line, "native texture format")
    require(run.count("\nviewport create ") == 5, "viewport view descriptors")
    for size, count in [((420, 320), 8), ((537, 391), 4)]:
        desc = descriptor(size, SCREEN, 'Some("independent UI")')
        require(run.count(f"wgpu_event=Device::create_texture({desc}) -> ") == count,
                f"wrong UI texture descriptor {size}")
    for size, count in [((3, 5), 1), ((420, 224), 2), ((537, 295), 2)]:
        desc = descriptor(size, NATIVE, 'Some("Pensieve RGBA8")')
        require(run.count(f"wgpu_event=Device::create_texture({desc}) -> ") == count,
                f"wrong viewport texture descriptor {size}")


def inspect(log, *, reupload=False):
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
    queue = number(one(r"wgpu_event=Created Queue (QueueId\(\d+,\d+\))", run))
    require(run.count("hit buffer_map_async ") == 1 and
            len(hits(prefix, "buffer_map_async")) == 1 and
            len(hits(run, "command_encoder_copy_buffer_to_buffer")) == 1 and
            hits(prefix, "command_encoder_copy_buffer_to_buffer")[0][-1] == 4,
            "unexpected map or buffer transfer")
    require(not hits(run, "command_encoder_copy_texture_to_buffer") and
            not hits(run, "command_encoder_copy_buffer_to_texture"), "texture staging")
    # Repeated field declarations after publication are not part of the initial upload.
    initial_fields = prefix[prefix.index("model field=0 "):].split("hit queue_submit ", 1)[0]
    model = []
    for i, size in enumerate((200, 60, 20)):
        start, resource = one(rf"model field={i} offset=(\d+) bytes={size} buffer=.*?id: ({BUFFER}).*", initial_fields)
        model.append((number(resource), int(start), size))
    require(len({r for r, _, _ in model}) == 3 and
            all(0 < r < 2**64 and 0 <= start < start+n <= 2**64 for r, start, n in model),
            "invalid or aliased parameters")
    ui = [number(one(rf'wgpu_event=Device::create_buffer\("egui_{label}_buffer".*\) -> ({BUFFER})',
                     prefix)) for label in ("uniform", "vertex", "index")]
    fence, order, direct, repeated = check_writes(prefix, steps, model, queue, ui, reupload)
    device = check_core(run, queue)
    check_formats(run)
    check_leases(run)
    require(len(set(ui)) == 3 and set(ui).isdisjoint(r for r, _, _ in model), "UI/model overlap")
    # A texture write must target the known, separately-created font atlas.
    font = one(r'wgpu_event=Device::create_texture\(.*"egui_texid_Managed\(0\)".*', prefix)
    font_id = hits(prefix.split(font)[1], "texture_create_view")[0][0]
    for _, tex, size, w, h, layers in hits(run, "queue_write_texture"):
        require(tex == font_id and size == w*h*4 and layers == 1 and h <= 32, "non-font texture upload")
    views = {}
    records = re.findall(rf"^wgpu_event=Texture::create_view\(({TEXTURE})\) -> ({VIEW})$", run, re.M)
    for (tex,), (parent, view) in zip(hits(run, "texture_create_view"), records, strict=True):
        require(raw("Texture", tex) == parent and raw("TextureView", number(view)) == view
                and view not in views, f"wrong parent {parent} or duplicate view {view}")
        views[view] = parent
    pairs = {}
    for gen, slot, view, tex in re.findall(
            rf"^viewport pair generation=(\d+) slot=(\d+) view=.*?id: ({VIEW}).*?id: ({TEXTURE}).*"
            r"TextureUsages\(TEXTURE_BINDING \| RENDER_ATTACHMENT\).*", run, re.M):
        require(views[view] == tex and (int(gen), int(slot)) not in pairs, "wrong pair")
        pairs[int(gen), int(slot)] = (view, tex)
    require(set(pairs) == {(1, 0), (1, 1), (2, 0), (2, 1)} and
            len({t for _, t in pairs.values()}) == 4 and
            all(number(tex) != font_id for _, tex in pairs.values()), "missing independent slots")
    require(len(hits(run, "queue_write_texture")) == 3, "unexpected font writes")
    groups = {}
    bindings = re.findall(r"^hit device_create_bind_group \d+ (\d+) (.*)$", run, re.M)
    names = re.findall(rf"^wgpu_event=Device::create_bind_group -> ({GROUP})$", run, re.M)
    for (count, fields), group in zip(bindings, names, strict=True):
        entries = [tuple(map(int, f.split(":"))) for f in fields.split()]
        require(len(entries) == int(count) and number(group) not in groups and
                raw("BindGroup", number(group)) == group, f"invalid or duplicate group {group}")
        groups[number(group)] = entries
    uniform, = [g for g, entries in groups.items() if entries == [(0, 0, ui[0], 0, 0)]]
    font_group, = [g for g, entries in groups.items() if entries[0][1] == 4
                   and number(views[raw("TextureView", entries[0][2])]) == font_id]
    registered = {}
    for image, group, view, tex in re.findall(
            rf"^viewport registered image=User\((\d+)\).*?id: ({GROUP}).*?id: ({VIEW}).*?id: ({TEXTURE}).*$",
            run, re.M):
        require(group == raw("BindGroup", number(group)), f"invalid registered group {group}")
        entries = groups[number(group)]
        require(len(entries) == 2 and views[view] == tex and entries[0] == (0, 4, number(view), 0, 0) and
                entries[1][:2] == (1, 2), "egui registration mismatch")
        require(int(image) not in registered, "duplicate registration")
        registered[int(image)] = (number(group), view, tex)
    require(set(registered) == {0, 1, 2, 3} and run.count("hit register_native_texture_with_sampler_options") == 4
            and run.count("\nviewport registered ") == 4,
            "registration count")
    _, _, chart, _, _, startup_ui = submissions(prefix)
    ordered(prefix, f"render begin {owner}\nhit queue_submit {queue} 1\n", f"{SUBMIT}{chart}\n",
            f"render submit=SubmissionIndex {{ index: {chart} }}\n", wait_for(chart),
            f"render complete {owner}\n", "viewport registered image=User(0) ",
            f"ui paint image=User(0) {owner}\n", f"{SUBMIT}{startup_ui}\n", callback(queue),
            wait_for(startup_ui), f"ui complete image=User(0) {owner}\n")
    check_images(run, registered)
    rows = []
    for step, block in enumerate(steps):
        fid, gen, slot, image = FRAMES[step]
        expected = step in (0, 2, 3)
        submits = submissions(block)
        require(len(submits) == 1 + int(expected) + 2 * (step < 4), "unexpected submission")
        width, height = (420, 320) if gen == 1 else (537, 391)
        native = descriptor((width, height-96), NATIVE)
        screen = descriptor((width, height), SCREEN)
        require(block.startswith(f"{step}\n"), "step order")
        end = f"step end {step} frame={fid} generation={gen} slot={slot} "
        require(end + f"rect=[[0.0 96.0] - [{width}.0 {height}.0]]\n" in block, "wrong reader")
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
        require(block.count(f"descriptor: {screen}") == len(screens), "wrong UI texture descriptor")
        render = None
        for marker in ("render begin ", "render submit=", "render complete "):
            require(block.count("\n" + marker) == int(step < 4),
                    f"step {step} missing or duplicate {marker.strip()}")
        require(block.count("\nviewport input ") == int(expected), "unexpected projection input count")
        if step < 4:
            render = submits[int(expected)]
            tag = f"generation={gen} slot={slot} frame={fid}"
            event = f"generation={gen} event=Render({slot}, {fid})"
            encoded = one(rf"viewport encode {tag} view=.*?id: ({VIEW}).*?id: ({TEXTURE}).*", block)
            require(encoded == (view, tex), "wrong encoded attachment")
            actual = one(rf"model attachment visible=(true|false) native=.*?id: ({VIEW}).*?id: ({TEXTURE}).*", block)
            require(actual == (str(step != 1).lower(), view, tex), "incorrect visibility or attachment")
            # The completion callback may run inside another submit. It must
            # still follow publication and precede Render notification and read.
            ordered(block, f"viewport encode {tag} ", f"descriptor: {native}",
                    f"hit command_encoder_begin_render_pass 1 {number(view)}\n",
                    "model attachment ", f"descriptor: {native}",
                    f"render begin {owner}\nhit queue_submit {queue} 1\n", f"{SUBMIT}{render}\n",
                    callback(queue), f"render submit=SubmissionIndex {{ index: {render} }}\n",
                    f"viewport submitted {tag} index=SubmissionIndex {{ index: {render} }}\n",
                    f"render complete {owner}\nviewport notify {event}\n",
                    f"viewport collect {event} slots=", f"viewport read {tag}\n",
                    f"hit command_encoder_begin_render_pass 1 {number(screens[-1][0])}\n")
            ordered(block, f"{SUBMIT}{submits[-2]}\n", wait_for(submits[-2]), f"viewport read {tag}\n")
        draws = hits(block, "render_pass_draw")
        computes = hits(block, "compute_pass_set_bind_group")
        require(draws == ([(6, 5, 0, 0)] if expected else []) and len(computes) == int(expected)
                and hits(block, "compute_pass_dispatch_workgroups") == ([(1, 1, 1)] if expected else []),
                "projection/footprint draw count")
        allowed = []
        if expected:
            require(computes[0][::2] == (0, 0), "wrong compute group index or offsets")
            compute = groups[computes[0][1]]
            require(len(compute) == 8 and [e[2:] for e in compute[:3]] == model and
                    all(e[:2] == (i, 0) for i, e in enumerate(compute)) and
                    compute[3][2:] == model[2] and compute[4][2:] == order and compute[5][-1] == 4 and
                    compute[6][-1] == 180 and compute[7][-1] == 368, "projection slices changed")
            projected, offset, size = compute[6][2:]
            native_input = one(rf"viewport input binding=(\d+) offset=(\d+) bytes=(\d+) "
                               rf"buffer=.*?id: ({BUFFER}), .*", block)
            require(native_input == ("0", str(offset), str(size), raw("Buffer", projected)),
                    "projection input binding or slice mismatch")
            fragment = hits(block, "render_pass_set_bind_group")[0][1]
            require(groups[fragment] == [(0, *compute[6][1:])], "draw not using Brush projection")
            ordered(block, f"hit compute_pass_set_bind_group 0 {computes[0][1]} 0\n",
                    "hit compute_pass_dispatch_workgroups 1 1 1\n",
                    "wgpu_event=Pass::set_bind_group 0 BindGroup with '' label\n",
                    "wgpu_event=ComputePass::dispatch [1, 1, 1]\n",
                    "hit queue_submit ", f"{SUBMIT}{submits[0]}\n", "viewport input binding=0 ",
                    f"hit command_encoder_begin_render_pass 1 {number(view)}\n",
                    f"hit render_pass_set_bind_group 0 {fragment} 0\n", "hit render_pass_draw 6 5 0 0\n",
                    "wgpu_event=Pass::set_bind_group 0 BindGroup with 'PLY projection' label\n",
                    "wgpu_event=RenderPass::draw 6 5 0 0\n", f"render begin {owner}\n", f"{SUBMIT}{render}\n")
            if step != 2:
                allowed.append(compute[7][2:])
        if step == 3:
            allowed.append((ui[0], 0, 16))
        require(direct[step] == allowed, f"step {step} unexpected direct writes {direct[step]}")
        # In this pinned renderer, the second font bind before the black
        # background is redundant. The user mesh must draw exactly six indices.
        ui_pass = block.rsplit("hit command_encoder_begin_render_pass ", 1)[1]
        indexed = hits(ui_pass, "render_pass_draw_indexed")
        require(len(indexed) == 3 + int(step == 4) and
                all(count > 0 and args == [1, 0, 0, 0] for count, *args in indexed) and
                indexed[1][0] == 30 and indexed[2][0] == 6, "unexpected UI draw arguments")
        require(hits(ui_pass, "render_pass_set_bind_group") ==
                [(0, uniform, 0)] + [(1, font_group, 0)]*2 + [(1, group, 0)] + [(1, font_group, 0)]*(step == 4),
                "wrong UI bindings")
        require(ui_pass.count(callback(queue)) == 1 and len(submissions(ui_pass)) == 1,
                f"step {step} UI callback queue or submission count")
        ordered(ui_pass, f"hit render_pass_set_bind_group 1 {group} 0\nhit render_pass_draw_indexed 6 1 0 0 0\n",
                f"ui paint image=User({image}) {owner}\n",
                f"wgpu_event=Pass::set_bind_group 1 BindGroup with 'egui_user_image_{image}' label\n",
                "wgpu_event=RenderPass::draw_indexed 6 1 0 0 0\n",
                f"hit queue_submit {queue} 1\n", f"{SUBMIT}{submits[-1]}\n",
                callback(queue), f"hit device_poll {device}\n", wait_for(submits[-1]),
                f"ui complete image=User({image}) {owner}\n", end)
        require(block.count("\nui paint ") == block.count("\nui complete ") == 1,
                "duplicate UI events")
        copies = hits(block, "command_encoder_copy_texture_to_texture")
        require(all(step == 3 and src == number(screens[-1][1]) and dst != src and
                    (w, h, layers) == (537, 391, 1) for src, dst, w, h, layers in copies), "unknown transfer")
        for src, dst, w, h, layers in copies:
            require(f"wgpu_event=CommandEncoder::copy_texture_to_texture {raw('Texture', src)} -> "
                    f"{raw('Texture', dst)} {(w, h, layers)}\n" in block, "core relay parameters disagree")
        rows.append(dict(submits=submits, step=step, frame=fid, generation=gen, slot=slot, attachment=view,
                         texture=tex, sample_view=sampled, sample_texture=parent, ui_group=group,
                         model=model, upload_submit=fence, render_submit=render, ui_submit=submits[-1],
                         image=image, callback_queue=raw("Queue", queue), reupload_bytes=repeated[step],
                         relay_bytes=sum(4*w*h for _, _, w, h, _ in copies)))
    require(not hits(prefix, "command_encoder_copy_texture_to_texture"), "setup transfer")
    startup = [buffer for _, buffer, _, _ in hits(prefix, "queue_write_buffer")[:2]]
    first_line = log.partition("(lldb) run\n")[0].count("\n") + 2
    check_passes(run, groups, registered, pairs, uniform, font_group, FRAMES, startup, first_line)
    return rows


def main(out):
    results, messages = {}, []
    for case in ("capture", "relay", "reupload"):
        log = (out / f"{case}.log").read_text()
        rows = inspect(log, reupload=case == "reupload")
        expected = [280, 0, 280, 280, 0, 0] if case == "reupload" else [0]*6
        require([r["reupload_bytes"] for r in rows] == expected, f"{case}: model reupload")
        total = sum(r["relay_bytes"] for r in rows)
        require(total == (537*391*4 if case == "relay" else 0), f"{case}: full-frame relay")
        results[case] = rows
        messages.append(f"PASS {case} samples=6 relay_bytes={total} reupload_bytes={expected}")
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
            messages.append("PASS rejected six missing draw/registration/read/completion/dispatch/step controls")
    for case, rows in results.items():
        (out / f"{case}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("\n".join(messages))


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except (ValueError, KeyError, IndexError, OSError) as error:
        sys.exit(f"viewport evidence rejected: {error}")
