"""Mutate copies of the current run only. Any accepted corruption fails the replay."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

from check_admission import ROOT
from check_deps import require
from recheck_scene import IMAGES, capture, check_image, check_rows, check_trace


def controls(out, raw, trace, nonce, pid, probe=None):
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
    require(len(cases) == 64, "original controls changed")
    for name, kind, data in variants(raw, trace):
        if kind == "rows":
            reject(name, check_rows, data, nonce, pid)
        else:
            reject(name, check_trace, data, nonce)
    require(len(cases) == 90, "review controls changed")
    for name, data in corruptions(trace):
        reject(name, check_trace, data, nonce)

    # Queue indices may skip. Renumber the whole causal chain consistently.
    shifted = re.sub(r"(returned submit index |waiting for submission index |submission_index: Some\("
                     r"|SubmissionIndex \{ index: )(\d+)", lambda m: m[1] + str(3*int(m[2])), trace)
    require(shifted != trace, "no submission numbers")
    check_trace(shifted, nonce)
    check_trace(overlap(shifted), nonce)
    if probe is not None:
        check_alias_boundaries()
        for name, rule in CHANNELS.items():
            cases.append(channel_control(out, probe, name, rule))
    positives = ["original", "skipped indices", "overlap"]
    for name, data, valid in (*lifetime_cases(trace), *schedule_cases(trace), *diagnostic_cases(trace),
                              *progress_cases(trace)):
        require(data != trace, f"ineffective {name}")
        if valid:
            check_trace(data, nonce)
            positives.append(name)
        else:
            reject(name, check_trace, data, nonce)
    if probe is not None:
        require(len(cases) == 171, "scene controls changed")
    (out / "positives.log").write_text("\n".join(positives) + "\n")
    (out / "controls.log").write_text("\n".join(cases) + "\n")
    print(f"PASS unmodified replay and {len(cases)} negative controls")


def overlap(trace):
    """Force a valid overlap even if this execution happened to serialize both submits."""
    lines = trace.splitlines(keepends=True)
    first = next(i for i, s in enumerate(lines) if s.startswith("ui paint image=User(0)"))
    end = next(i for i, s in enumerate(lines) if s.startswith("viewport pair "))
    begin = next(i for i in range(first-1, -1, -1) if lines[i].startswith("wgpu_event=TextureView::drop "))
    block = lines[begin:end]
    fields = [s for s in block if s.startswith("model field")]
    allocations = [s for s in block if s.startswith('wgpu_event=Device::create_buffer("")')]
    calls = [s for s in block if s.startswith(("wgpu_event=Queue::submit", "wgpu_event=Queue::on_submitted",
                                              "wgpu_event=Device::poll Wait", "wgpu_event=Device::maintain:"))]
    returns = [s for s in calls if "returned submit index" in s]
    require(len(returns) == 2 and len(calls) == 12 and len(fields) == 3, "invalid upload interval")
    rest = [s for s in block if s not in fields and s not in calls and s not in allocations]
    finish = rest.index("wgpu_event=Finished encoding render pass (success)\n")
    start = "wgpu_event=Queue::submit\n"
    tail = []
    for result in returns:
        index = result.split()[-1]
        tail.extend([next(s for s in calls if "work_done QueueId" in s),
                     "wgpu_event=Queue::on_submitted_work_done\n",
                     next(s for s in calls if f"index: Some({index})" in s),
                     next(s for s in calls if s.endswith(f"index {index}\n") and "maintain:" in s)])
    concurrent = allocations + fields + [start, rest[finish], start] + returns + tail
    return "".join(lines[:begin] + rest[:finish] + concurrent + rest[finish+1:] + lines[end:])



def lifetime_cases(trace):
    """One changed lifetime at a time, preserving the actual generation."""
    match = re.search(r"^wgpu_event=Buffer::get_mapped_range (BufferId\((\d+),(\d+)\)) "
                      r"offset 0 size Some\(2506752\)\n(?=wgpu_event=Buffer::drop \1\n)", trace, re.M)
    require(match, "missing readback site")
    read, key = match[0], match[1]
    drop = f"wgpu_event=Buffer::drop {key}\n"
    unmap = f"wgpu_event=Buffer::unmap {key}\n"
    destroy = f"wgpu_event=Buffer::destroy {key}\n"
    require(read + drop in trace, "unexpected readback teardown")
    before, after = trace.split(read + drop, 1)
    model = re.search(r"^model field=0 .*?id: (BufferId\(\d+,\d+\))", trace, re.M)[1]
    aliased, count = re.subn(r"(?<!\w)" + re.escape(key), model, trace)
    require(count == 5, "wrong readback handle use count")
    yield "model-readback-alias", aliased, False
    yield "model overrun", re.sub(r"(^model field=0 .*?, size: )\d+", r"\g<1>16", trace, 1, flags=re.M), False
    create = 'wgpu_event=Device::create_buffer("") -> '
    next_id = f"BufferId({match[2]},{int(match[3])+1})"
    for name, replacement in [
        ("unmap-before-read", unmap + read + drop),
        ("drop-before-read", drop + read),
        ("destroy before read", destroy + read + drop),
        ("missing diagnostic drop", read),
        ("same generation reallocation", read + drop + create + key + "\n"),
        ("overlapping generations", create + next_id + "\n" + read + drop),
        ("mapped range overrun", read.replace("offset 0", "offset 4") + drop),
        ("double unmap", read + unmap + unmap + drop),
    ]:
        yield name, before + replacement + after, False
    yield "unmap after read", before + read + unmap + drop + after, True
    yield "destroy after read", before + read + destroy + drop + after, True
    slot = max(map(int, re.findall(r"BufferId\((\d+),", trace))) + 1
    unrelated = (f'wgpu_event=Device::create_buffer("other", mapped_at_creation) -> BufferId({slot},1)\n'
                 f'wgpu_event=Buffer::unmap BufferId({slot},1)\nwgpu_event=Buffer::drop BufferId({slot},1)\n'
                 f'{create}BufferId({slot},2)\nwgpu_event=Buffer::drop BufferId({slot},2)\n')
    yield "unrelated and recycled buffers", before + unrelated + read + drop + after, True


def schedule_cases(trace):
    lines = overlap(trace).splitlines(keepends=True)
    marker = "wgpu_event=Queue::submit returned submit index "
    i = next(i for i, line in enumerate(lines) if line.startswith(marker) and lines[i+1].startswith(marker))
    a, b = sorted(lines[i:i+2], key=lambda line: int(line[len(marker):]))
    first, second = a.split()[-1], b.split()[-1]
    # The starts already straddle the UI pass end. Interleave callback
    # registrations and waits so a globally sorted parser cannot pass.
    events = lines[i+2:i+10]
    mixed = [events[j] for j in (0, 4, 1, 5, 6, 2, 7, 3)]
    head, tail = lines[:i], lines[i+10:]
    reverse = head + [b, a] + mixed + tail
    yield "overlapping returns", "".join(reverse), True
    yield "duplicate index", "".join(head + [a, a] + mixed + tail), False
    yield "missing callback", "".join(head + [b, a] + mixed[1:] + tail), False
    yield "return before call", "".join(head[:-3] + [b] + head[-3:] + [a] + mixed + tail), False
    wrong = "".join(reverse).replace(f"submission_index: Some({first})", f"submission_index: Some({second})", 1)
    yield "wrong overlap wait", wrong, False

    # Fully serialize both complete chains with the larger index first.
    pair = {ret: events[j:j+4] for ret, j in zip(lines[i:i+2], (0, 4), strict=True)}
    serial = head[:-2] + [b] + pair[b] + head[-2:] + [a] + pair[a] + tail
    yield "serial order", "".join(serial), False
    valid = head[:-2] + [a] + pair[a] + head[-2:] + [b] + pair[b] + tail
    yield "serial upload", "".join(valid), True

    complete = next(line for line in tail if line.startswith("ui complete image=User(0)"))
    tail.remove(complete)
    boundary = next(j for j, line in enumerate(tail) if line.startswith("wgpu_event=Device::create_texture"))
    delayed = reverse[:i+10] + tail[:boundary] + ["wgpu_event=Device::poll Poll\n", complete] + tail[boundary:]
    yield "completion after temporary view release", "".join(delayed), True
    yield "duplicate delayed completion", "".join(delayed).replace(complete, complete * 2, 1), False
    yield "missing delayed completion", "".join(delayed).replace(complete, "", 1), False
    crossed = tail[:boundary+1] + [complete] + tail[boundary+1:]
    yield "completion crossed boundary", "".join(reverse[:i+10] + crossed), False

    # Put UI submission before the model fields to make the assignment unique.
    start, finish, _ = head[-3:]
    fields = [s for s in head if s.startswith("model field")]
    prefix = [s for s in head[:-3] if s not in fields] + [finish]
    ui = [start, a] + pair[a][:2]
    upload = fields + [start, b] + pair[b]
    wait_ui = pair[a][2:]
    early = ui + upload + [complete]
    for name, chain, valid in [
        ("higher wait delivers UI completion", early + wait_ui, True),
        ("delivery during UI wait", ui + upload + wait_ui[:1] + [complete, wait_ui[1]], True),
        ("before UI submit", [complete] + ui + upload + wait_ui, False),
        ("before UI registration", ui[:2] + upload + [complete] + ui[2:] + wait_ui, False),
        ("before covering maintain", ui + upload[:-1] + [complete, upload[-1]] + wait_ui, False),
        ("wrong early queue", ui + upload + [complete.replace("queue=", "queue=9")] + wait_ui, False),
        ("wrong early image", ui + upload + [complete.replace("User(0)", "User(1)")] + wait_ui, False),
        ("duplicate early completion", early + wait_ui + [complete], False),
        ("missing early completion", ui + upload + wait_ui, False),
        ("missing UI wait after delivery", early, False),
        ("missing UI maintain after delivery", early + wait_ui[:1], False),
        ("wrong UI wait after delivery", early + [pair[b][2], wait_ui[1]], False),
        ("wrong upload wait before delivery", ui + upload[:-2] + wait_ui + [complete] + wait_ui, False),
    ]:
        yield name, "".join(prefix + chain + tail), valid
    lower = head[:-2] + [a] + pair[a] + head[-2:] + [b] + pair[b][:2] + [complete] + pair[b][2:]
    yield "lower wait cannot cover UI", "".join(lower + tail), False

    # The loader can poll inside submit, but a bare return supplies no
    # evidence of progress between that return and the explicit wait.
    entered = ui + fields + [start]
    returned = [b] + pair[b] + wait_ui
    for name, chain, valid in [
        ("completion inside upload submit", entered + [complete] + returned, True),
        ("completion before upload submit", entered[:-1] + [complete, start] + returned, False),
        ("completion after bare return", entered + [b, complete] + returned[1:], False),
        ("completion before registration ends", ui[:-1] + fields + [start, complete, ui[-1]] + returned, False),
        ("missing covering return", entered + [complete] + returned[1:], False),
        ("wrong image inside submit", entered + [complete.replace("User(0)", "User(1)")] + returned, False),
        ("wrong owner inside submit", entered + [complete.replace("queue=", "queue=9")] + returned, False),
        ("duplicate inside submit", entered + [complete, complete] + returned, False),
        ("missing upload wait inside submit", entered + [complete, b] + pair[b][:2] + wait_ui, False),
        ("missing UI wait inside submit", entered + [complete, b] + pair[b], False),
        ("wrong UI wait inside submit", entered + [complete, b] + pair[b] + pair[b][2:], False),
    ]:
        yield name, "".join(prefix + chain + tail), valid


def diagnostic_cases(trace):
    """Straddle one parameter copy with the previous request's final poll."""
    lines = trace.splitlines(keepends=True)
    poll = "wgpu_event=Device::poll Wait { submission_index: None, timeout: Some(1s) }\n"
    for i, line in enumerate(lines):
        if line.startswith("wgpu_event=Queue::submit returned submit index "):
            index = line.split()[-1]
        if not (line.startswith("wgpu_event=CommandEncoder::copy_buffer_to_buffer ")
                and line.endswith(" Some(20)bytes\n")):
            continue
        submit = lines.index("wgpu_event=Queue::submit\n", i)
        if any(s.startswith("wgpu_event=Device::maintain:") for s in lines[i:submit]):
            continue
        maintain = f"wgpu_event=Device::maintain: waiting for submission index {index}\n"
        prefix, rest = lines[:i] + [poll, line], lines[i+1:]
        yield "poll across parameter copy", "".join(prefix + [maintain] + rest), True
        yield "missing trailing maintain", "".join(prefix + rest), False
        yield "wrong trailing maintain", "".join(prefix + [maintain.replace(index, index+"0")] + rest), False
        yield "duplicate trailing maintain", "".join(prefix + [maintain, maintain] + rest), False
        late = prefix + lines[i+1:submit+1] + [maintain] + lines[submit+1:]
        yield "trailing maintain after submit", "".join(late), False
        return
    raise ValueError("no parameter copy control site")


def progress_cases(trace):
    """The first 60-byte parameter read needs its own poll after map_async."""
    lines = trace.splitlines(keepends=True)
    copy = next(i for i, line in enumerate(lines) if line.startswith("wgpu_event=CommandEncoder::copy_buffer_to_buffer ")
                and line.endswith(" Some(60)bytes\n"))

    def after(pos, prefix):
        return next(i for i in range(pos+1, len(lines)) if lines[i].startswith("wgpu_event=" + prefix))

    index = lines[after(copy, "Queue::submit returned submit index ")].split()[-1]
    mapped = after(copy, "Buffer::map_async ")
    read = after(mapped, "Buffer::get_mapped_range ")
    unmap = after(read, "Buffer::unmap ")
    poll = "wgpu_event=Device::poll Wait { submission_index: None, timeout: Some(1s) }\n"
    maintain = f"wgpu_event=Device::maintain: waiting for submission index {index}\n"
    prefix = lines[:mapped+1]
    before = lines[mapped+1:read]
    require(poll in before and maintain in before, "missing parameter progress control site")
    stripped = [s for s in before if s not in (poll, maintain)]
    yield "no-parameter-progress", "".join(prefix + stripped + lines[read:]), False
    yield "progress before map", "".join(lines[:mapped] + before + [lines[mapped]] + lines[read:]), False
    moved = [lines[read], lines[unmap]] + before + lines[read+1:unmap] + lines[unmap+1:]
    yield "progress after unmap", "".join(prefix + moved), False
    rest = before + lines[read+1:]
    across = [poll, lines[read], maintain]
    yield "first poll unfinished at read", "".join(prefix + across + rest), False
    yield "extra poll across read", "".join(prefix + [poll, maintain] + across + rest), True
    yield "repeated parameter poll", "".join(prefix + [poll, maintain] + lines[mapped+1:]), True


def variants(raw, trace):
    """The 26 independent review cases, generated from this run only."""
    repeat = r"\g<0>\n\g<0>"
    for name, pattern, repl, count in [
        ("extra-device", r"^wgpu_event=Adapter::request_device$", repeat, 1),
        ("conflicting-adapter", r"^adapter=AdapterInfo .*$",
         lambda m: m[0] + "\n" + m[0].replace("Metal", "Vulkan"), 1),
        ("adapter-no-tail", r"^adapter=AdapterInfo .*$", "adapter=AdapterInfo backend: Metal,", 1),
        ("all-indexed-draw-missing", r"^wgpu_event=RenderPass::draw_indexed .*\n", "", 0),
        ("all-texture-readback-missing", r"^wgpu_event=CommandEncoder::copy_texture_to_buffer.*\n", "", 0),
        ("missing-user-binding", r"^wgpu_event=Pass::set_bind_group .*egui_user_image_.*\n", "", 0),
        ("wrong-user-binding", r"^wgpu_event=Pass::set_bind_group 1 BindGroup with 'egui_user_image_1' label$",
         lambda m: m[0].replace("image_1", "image_2"), 1),
        ("duplicate-encode", r"^viewport encode .+$", repeat, 1),
        ("wrong-encode-frame", r"^viewport encode generation=1 slot=0 frame=1 ",
         "viewport encode generation=1 slot=1 frame=999 ", 1),
        ("omit-encodes", r"^viewport encode .*\n", "", 0),
        ("missing-paint", r"^ui paint .*\n", "", 1),
        ("repeat-end", r"^scene end .+$", repeat, 1),
        ("wrong-index", r"^viewport submitted .*$", r"\g<0>1", 1),
        ("truncated-dispatch", r"^wgpu_event=ComputePass::dispatch .*$", "wgpu_event=ComputePass::dispatch", 1),
        ("missing-queue-single", r"^wgpu_event=Queue::submit\n", "", 1),
        ("duplicate-draw", r"^wgpu_event=RenderPass::draw .*$", repeat, 1),
        ("duplicate-trusted", r"^trusted request .*$", repeat, 1),
        ("owner-conflict", r"^ui paint .*$", r"\g<0>0", 1),
        ("duplicate-indexed-draw", r"^wgpu_event=RenderPass::draw_indexed 6 1 0 0 0$", repeat, 1),
        ("orphan-last-queue", r"\Z", "wgpu_event=Queue::submit\nwgpu_event=Queue::submit returned submit index 999\n", 1),
    ]:
        changed, n = re.subn(pattern, repl, trace, count, flags=re.M)
        require(n and changed != trace, "ineffective " + name)
        yield name, "trace", changed

    lines = trace.splitlines(keepends=True)
    start = next(i for i, s in enumerate(lines) if s.startswith("scene begin ") and s.endswith(" 7 2\n"))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("scene end "))
    queues = [s for s in lines[start:end] if s.startswith("wgpu_event=Queue::submit")]
    require(len(queues) == 8, "expected four step 7 submissions")
    rest = [s for s in lines[start:end] if not s.startswith("wgpu_event=Queue::submit")]
    for name, moved in [
        ("all-step7-queues-missing", []),
        ("start-return-reversed", [s for pair in zip(queues[1::2], queues[::2], strict=True) for s in pair]),
        ("step7-no-queues-between-callbacks", queues),
    ]:
        yield name, "trace", "".join(lines[:start] + moved + rest + lines[end:])
    rows = raw.splitlines()
    yield "drop-step17", "rows", "\n".join(rows[:18] + rows[19:])
    yield "duplicate-end", "rows", "\n".join(rows + rows[-1:])
    yield "truncate-status", "rows", "\n".join(rows[:-2] + [rows[-2][:-5]] + rows[-1:])


def corruptions(trace):
    repeat = r"\g<0>\n\g<0>"
    for name, pattern, change in [
        ("wrong queue identity", r"^wgpu_event=Queue::on_submitted_work_done QueueId\(\d+,\d+\)", r"\g<0>0"),
        ("wrong prepare device", r"^egui prepare native .*", r"\g<0>0"),
        ("wrong producer device", r"^render begin .*", r"\g<0>0"),
        ("wrong parent texture", r"^viewport pair .*?TextureId\(\d+,", r"\g<0>9"),
        ("wrong encoded view", r"^viewport encode .*?TextureViewId\(\d+,", r"\g<0>9"),
        ("wrong attachment", r"^model attachment .*?TextureId\(\d+,", r"\g<0>9"),
        ("wrong registered group", r"^viewport registered .*?BindGroupId\(\d+,", r"\g<0>9"),
        ("wrong registered texture", r"^viewport registered image=User\(1\).*?TextureId\(\d+,", r"\g<0>9"),
        ("duplicate registration", r"^viewport registered .*", repeat),
        ("wrong notification", r"^viewport notify .*Render\(0, ", r"\g<0>9"),
        ("wrong collection", r"^viewport collect .*Ready\(", r"\g<0>9"),
        ("wrong slot", r"^wgpu_event=Pass::set_bind_group 1 (?=.*egui_user_image_1)", "wgpu_event=Pass::set_bind_group 2 "),
        ("rebind before draw", r"^wgpu_event=Pass::set_bind_group 1 .*egui_user_image_1.*",
         r"\g<0>\nwgpu_event=Pass::set_bind_group 1 BindGroup with 'egui_texid_Managed(0)' label"),
        ("missing pass end", r"^wgpu_event=Finished encoding render pass .*\n", ""),
        ("missing one indexed draw", r"^wgpu_event=RenderPass::draw_indexed 6 .*\n", ""),
        ("duplicate poll", r"^wgpu_event=Device::poll Wait .*Some\(\d+\).*", repeat),
        ("wrong poll", r"^wgpu_event=Device::poll Wait .*Some\((?=\d+\))", r"\g<0>9"),
        ("duplicate copy", r"^wgpu_event=CommandEncoder::copy_texture_to_buffer .*", repeat),
        ("wrong readback source", r"^wgpu_event=CommandEncoder::copy_texture_to_buffer TextureId\(\d+,", r"\g<0>9"),
        ("wrong readback buffer", r"^wgpu_event=CommandEncoder::copy_texture_to_buffer .*BufferId\(\d+,", r"\g<0>9"),
        ("wrong mapping", r"^wgpu_event=Buffer::map_async BufferId\(\d+,(?=.*2506752)", r"\g<0>9"),
        ("missing mapped range", r"^wgpu_event=Buffer::get_mapped_range .*2506752.*\n", ""),
        ("missing copy submission", r"(^wgpu_event=CommandEncoder::copy_texture_to_buffer .*\n"
         r"(?:[^\n]*\n)*?)wgpu_event=Queue::submit\nwgpu_event=Queue::submit returned .*?\n", r"\1"),
        ("early complete", r"(^ui paint .*\n)((?:[^\n]*\n)*?)(ui complete .*\n)", r"\1\3\2"),
        ("truncated teardown", r"^wgpu_event=Texture::drop .*\n\Z", ""),
    ]:
        changed, n = re.subn(pattern, change, trace, 1, flags=re.M)
        require(n and changed != trace, "ineffective " + name)
        yield name, changed


# The launcher execs the same probe. PID, nonce, stdout and frames pass through
# capture unchanged. Save stderr on both sides and check the exact transformation.
CHANNELS = {
    "all-step7-queues-missing": "/^scene begin .* 7 2$/ {active=1} /^scene end / {active=0} "
                                "!(active && /^wgpu_event=Queue::submit/) {print}",
    "wrong-user-binding": '{if (!done && /Pass::set_bind_group 1 .*egui_user_image_1/) '
                          '{sub("egui_user_image_1","egui_user_image_2");done=1} print}',
    "all-texture-readback-missing": "!/^wgpu_event=CommandEncoder::copy_texture_to_buffer/ {print}",
    "extra-device": "{print} /^wgpu_event=Adapter::request_device$/ {print}",
    "unmap-before-read": r'/^wgpu_event=Buffer::get_mapped_range .*2506752/ && !done '
                         '{print "wgpu_event=Buffer::unmap " $2; done=1} {print}',
    "drop-before-read": r'/^wgpu_event=Buffer::get_mapped_range .*2506752/ && !done '
                        '{held=$0; done=1; next} {print} held {print held;held=""}',
    "model-readback-alias": r'''
        /^model field=0 / && !model {
            match($0, /BufferId\([0-9]+,[0-9]+\)/)
            model = substr($0, RSTART, RLENGTH)
        }
        /^wgpu_event=Device::create_buffer\("diagnostic UI only"\)/ && !dest {dest = $NF}
        {
            # Match the left boundary in lifetime_cases, even after a CommandBufferId.
            while (dest && (p = index($0, dest))) {
                prefix = substr($0, 1, p-1)
                printf "%s%s", prefix, (prefix ~ /[[:alnum:]_]$/ ? dest : model)
                $0 = substr($0, p+length(dest))
            }
            print
        }''',
    "no-parameter-progress": r'/^wgpu_event=CommandEncoder::copy_buffer_to_buffer .* Some\(60\)bytes/ '
                             r'&& !done {param=1} param && /^wgpu_event=Buffer::map_async / {active=1} '
                             r'active && /^wgpu_event=Buffer::get_mapped_range / {done=1;param=0;active=0} '
                             r'!(active && /^wgpu_event=Device::(poll Wait|maintain:)/) {print}',
}


def check_alias_boundaries():
    """Exercise both ID assignments regardless of the live allocator's choices."""
    for command in ("CommandBufferId(1,2)", "CommandBufferId(9,2)"):
        trace = ("model field=0 id: BufferId(3,1)\n"
                 'wgpu_event=Device::create_buffer("diagnostic UI only") -> BufferId(1,2)\n'
                 "wgpu_event=CommandEncoder::copy_texture_to_buffer TextureId(0,1) -> BufferId(1,2) (1040, 576, 1)\n"
                 f"wgpu_event=CommandBuffer::drop {command}\n"
                 "wgpu_event=Buffer::map_async BufferId(1,2) offset 0 size Some(2506752)\n"
                 "wgpu_event=Buffer::get_mapped_range BufferId(1,2) offset 0 size Some(2506752)\n"
                 "wgpu_event=Buffer::drop BufferId(1,2)\n")
        expected = next(data for name, data, _ in lifetime_cases(trace) if name == "model-readback-alias")
        result = subprocess.run(["awk", CHANNELS["model-readback-alias"]], input=trace.encode(),
                                env=dict(os.environ, LC_ALL="C"), stdout=subprocess.PIPE, check=True)
        require(result.stdout == expected.encode(), f"unexpected channel mutation with {command}")


def channel_control(out, probe, name, rule):
    path = out / name
    path.mkdir()
    relative = path.relative_to(ROOT)
    launcher = path / "channel.sh"
    launcher.write_text("#!/bin/bash\nexec " + shlex.quote(str(probe.relative_to(ROOT)))
                        + " 2> >(tee " + shlex.quote(str(relative / "unfiltered.log"))
                        + " | LC_ALL=C awk " + shlex.quote(rule) + " >&2)\n")
    launcher.chmod(0o700)
    result = subprocess.run([sys.executable, "-B", "tools/test_recheck_scene.py", relative],
                            cwd=ROOT, text=True, capture_output=True, timeout=150)
    (path / "rejection.log").write_text(result.stdout + result.stderr)
    require(result.returncode == 1 and not result.stdout and result.stderr.startswith("REJECT ")
            and "PASS" not in result.stderr, f"invalid channel result for {name}")
    raw = (path / "scene.jsonl").read_text()
    _, nonce, _ = json.loads(raw.splitlines()[0])
    clean = (path / "unfiltered.log").read_text()
    check_trace(clean, nonce)
    expected = next((data for key, _, data in variants(raw, clean) if key == name), None)
    if expected is None:
        expected = next(data for key, data, _ in (*lifetime_cases(clean), *progress_cases(clean)) if key == name)
    require((path / "metal.log").read_text() == expected, "unexpected channel mutation")
    try:
        check_trace(expected, nonce)
    except ValueError as error:
        require(result.stderr == f"REJECT {error}\n", "channel failed for a different reason")
    else:
        raise ValueError("accepted " + name)
    return f"rejected live {name} exit=1 {result.stderr.strip()}"


if __name__ == "__main__":
    directory = ROOT / sys.argv[1]
    try:
        capture(directory, directory / "channel.sh")
    except ValueError as failure:
        sys.exit(f"REJECT {failure}")
