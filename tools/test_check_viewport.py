"""Black-box mutations of a real #114 capture. Never modify the input logs."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from check_deps import require
from check_texture_transfers import raw
from check_viewport import hits, submissions, wait_for
from check_zero_copy import GROUP, number


def replace(log, marker, replacement):
    require(marker in log, f"missing injection site {marker}")
    return log.replace(marker, replacement, 1)


def insert(log, marker, events):
    # Keep both LLDB breakpoint totals consistent. A missing hit count is a
    # different failure from accepting the evidence with the new events.
    log = replace(log, marker, events + marker)
    for name in set(re.findall(r"^hit (\w+)", events, re.M)):
        pattern = rf"^(.*::{name}\b.*hit count = )\d+"
        log, n = re.subn(pattern, lambda m: m[1] + str(len(hits(log, name))), log, flags=re.M)
        require(n == 2, name)
    return log


def camera(log, buffer, offset):
    queue, old, start, size = hits(log.split("step begin 0\n")[1], "queue_write_buffer")[0]
    require((start, size) == (0, 368), "unexpected camera")
    log = replace(log, f"hit queue_write_buffer {queue} {old} 0 368\n",
                  f"hit queue_write_buffer {queue} {buffer} {offset} 368\n")
    return replace(log, f"7:0:{old}:0:368\n", f"7:0:{buffer}:{offset}:368\n")


def regressions(log):
    model = hits(log, "queue_write_buffer")[3:6]
    _, buffer, begin, _ = model[0]
    events = "".join(f"hit queue_validate_write_buffer {q} {b} {o} {n}\n"
                     "wgpu_event=Queue::create_staging_buffer\n"
                     f"hit queue_write_staging_buffer {q} {b} {o}\n" for q, b, o, n in model)
    details = [f"{raw('Buffer', b)} write=[{o},{o+n}) overlap=[{o},{o+n}) bytes={n}"
               for _, b, o, n in model]
    yield "staging", insert(log, "step begin 0\n", events), ["staging", *details, "total=280"]
    yield "alias", camera(log, buffer, begin), [
        f"{raw('Buffer', buffer)} write=[0,368) overlap=[0,200) bytes=200", "total=200"]
    release = "viewport notify generation=1 event=Release(0, 1)\n"
    missing = replace(log, release, "")
    yield "missing-release", missing, ["Release(0, 1)"]
    read = "viewport read generation=1 slot=0 frame=1\n"
    yield "early-lease", replace(missing, read, read + release), ["Release(0, 1)", "before"]
    submit = "wgpu_event=Queue::submit returned submit index "
    paint = log.index("ui paint image=User(1)")
    yield "invalid-submit", log[:paint] + re.sub(submit + r"\d+", submit + "0", log[paint:], count=1), [
        "submit index 0"]
    yield "redraw-device", re.sub(r"hit device_create_bind_group \d+ 8 ",
                                  "hit device_create_bind_group 999 8 ", log, count=1), [
        "device_create_bind_group", "999"]


def run_case(source, dest, checker, log, case="capture"):
    dest.mkdir()
    for name in ("capture", "relay", "reupload"):
        path = dest / f"{name}.log"
        if name == case:
            path.write_text(log)
        else:
            shutil.copyfile(source / path.name, path)
    result = subprocess.run([sys.executable, "-B", checker, dest], capture_output=True)
    (dest / "stdout").write_bytes(result.stdout)
    (dest / "stderr").write_bytes(result.stderr)
    (dest / "exit").write_text(f"{result.returncode}\n")
    print(f"{dest.name} exit={result.returncode} stdout_bytes={len(result.stdout)} "
          f"stderr={result.stderr.decode().strip()}", flush=True)
    return result


def additional(log):
    queue, buffer, start, size = hits(log, "queue_write_buffer")[3]
    direct = f"hit queue_write_buffer {queue} {buffer} {start+196} 16\nwgpu_event=Queue::write_buffer\n"
    validate = f"hit queue_validate_write_buffer {queue} {buffer} {start} {size}\n"
    commit = f"hit queue_write_staging_buffer {queue} {buffer} {start}\n"
    staged = validate + "wgpu_event=Queue::create_staging_buffer\n" + commit
    for label, marker in (("before", "step begin 0\n"), ("inside", "step end 1 frame="),
                          ("between", "step begin 3\n"), ("tail", "PASS viewport capture\n")):
        yield f"direct-{label}", insert(log, marker, direct), ["overlap=[196,200)", "total=4"]
        yield f"staged-{label}", insert(log, marker, staged), ["staging", "total=200"]
    yield "unmatched", insert(log, "step begin 0\n", validate), ["unpaired staging"]
    yield "reversed", insert(log, "step begin 0\n", commit + validate), ["staging destination"]
    yield "different-offset", insert(log, "step begin 0\n", validate + commit.replace(" 0\n", " 4\n")), [
        "staging destination"]
    yield "core-draw", replace(log, "RenderPass::draw 6 5", "RenderPass::draw 6 4"), ["core draw"]
    yield "core-indexed", replace(log, "RenderPass::draw_indexed 6 1 ", "RenderPass::draw_indexed 9 1 "), [
        "core draw_indexed"]
    yield "core-dispatch", replace(log, "ComputePass::dispatch [1, 1, 1]", "ComputePass::dispatch [1, 1, 2]"), [
        "core dispatch"]
    yield "core-format", replace(log, "format: Rgba8Unorm", "format: Rgba8UnormSrgb"), ["format"]
    yield "view-format", replace(log, "format: Some(Rgba8Unorm)", "format: Some(Bgra8Unorm)"), ["format"]
    first, second, _, _, upload, *_ = submissions(log)
    yield "repeat-submit", replace(log, f"returned submit index {second}\n", f"returned submit index {first}\n"), [
        f"invalid submit index {first}"]
    yield "wrong-wait", replace(log, f"submission_index: Some({upload})", "submission_index: Some(0)"), [
        "upload completion"]
    yield "last-release", replace(log, "viewport notify generation=2 event=Release(0, 4)\n", ""), [
        "Release(0, 4)"]
    yield "adjacent", camera(log, buffer, start + size), []
    yield "generation", camera(log, buffer + (1 << 32), start), []


def lifecycle(log):
    """One independent mutation per render, registered model image or UI sample."""
    for step in range(6):
        start = log.index(f"step begin {step}\n")
        end = log.index(f"step end {step} ")
        before, block, after = log[:start], log[start:end], log[end:]
        if step < 4:
            frame = step + 1
            complete, = re.findall(r"^render complete .*\n", block, re.M)
            removed = replace(block, complete, "")
            yield f"missing-complete-{frame}", before + removed + after, ["render complete"]
            read, = re.findall(r"^viewport read .*\n", block, re.M)
            late = replace(removed, read, read + complete)
            yield f"late-complete-{frame}", before + late + after, ["render complete"]
            submit, = re.findall(r"^render submit=.*\n", block, re.M)
            zero = replace(block, submit, "render submit=SubmissionIndex { index: 0 }\n")
            yield f"render-zero-{frame}", before + zero + after, ["render submit"]
        if step in (0, 2, 3):
            slot = "Pass::set_bind_group 0 BindGroup with 'PLY projection' label"
            changed = replace(block, slot, slot.replace("group 0", "group 1"))
            yield f"projection-slot-{step+1}", before + changed + after, ["projection"]
        # Alter only the callback registered for the final sampled UI submit.
        paint = block.index("ui paint image=")
        callback, = re.findall(r"^wgpu_event=Queue::on_submitted_work_done QueueId.*\n", block[paint:], re.M)
        wrong = re.sub(r",(\d+)\)", lambda m: f",{int(m[1])+1})", callback)
        changed = replace(block[paint:], callback, wrong)
        yield f"ui-queue-{step}", before + block[:paint] + changed + after, ["callback queue"]

    for image in (1, 2, 3):
        unregister = f"viewport unregister image=User({image})\n"
        removed = replace(log, unregister, "")
        yield f"missing-unregister-{image}", removed, ["unregister", f"User({image})"]
        last = removed.rindex(f"ui paint image=User({image})")
        early = removed[:last] + unregister + removed[last:]
        yield f"early-unregister-{image}", early, ["unregister", f"User({image})"]


def registration_controls(log):
    # Keep subsequent valid samples, including both redraws after resize.
    for image, first in ((1, 0), (3, 3)):
        app = log.index(f"viewport registered image=User({image}) ")
        create = log.rindex("hit register_native_texture_with_sampler_options\n", 0, app)
        end = log.index("\n", app) + 1
        after = log.index("\n", log.index(f"step end {first} ")) + 1
        for label, start, reason in (("group", create, "before bind group creation"),
                                     ("app", app, "before application registration")):
            changed = log[:start] + log[end:after] + log[start:end] + log[after:]
            yield f"late-{label}-{image}", changed, [f"step {first}", f"User({image})", reason]


def binding_controls(log):
    for image in (1, 2, 3):
        token = f"viewport unregister image=User({image})\n"
        yield f"duplicate-unregister-{image}", replace(log, token, token * 2), ["unregister", f"User({image})"]
    for step in (0, 2, 3):
        start = log.index(f"step begin {step}\n")
        token = "viewport input binding=0 "
        changed = replace(log[start:], token, "viewport input binding=1 ")
        yield f"projection-input-{step+1}", log[:start] + changed, ["projection input"]


def pass_controls(log):
    """Keep all events and totals. Change only the effective binding or its lifetime."""
    font = "wgpu_event=Pass::set_bind_group 1 BindGroup with 'egui_texid_Managed(0)' label\n"
    draw = "wgpu_event=RenderPass::draw_indexed 6 1 0 0 0\n"
    for step in range(6):
        start = log.index(f"step begin {step}\n")
        end = log.index(f"step end {step} ")
        before, block, after = log[:start], log[start:end], log[end:]
        prior, rest = block.split(draw)
        # Moving the toolbar bind leaves its draw unbound, then overwrites the model.
        moved = "".join(prior.rsplit(font, 1))
        yield f"{step}-core-font-overwrite", before + moved + font + draw + rest + after, [
            "effective slot 1", "core None", "egui_texid_Managed(0)"]
        if step == 4:
            overlay = replace(rest, font, "")
            yield "4-overlay-overwrite", before + prior + font + draw + overlay + after, [
                "draw_indexed 6", "effective slot 1", "egui_user_image_3", "egui_texid_Managed(0)"]
            bad = replace(rest, font, font.replace("egui_texid_Managed(0)", "egui_user_image_99"))
            yield "4-wrong-core-label", before + prior + draw + bad + after, [
                "effective slot 1", "egui_user_image_99", "egui_texid_Managed(0)"]
        if step in (0, 3):
            create = block.index("hit device_create_texture ")
            encode = block.index("viewport encode ", create)
            later = block.index("render begin ", encode)
            late = block[:create] + block[encode:later] + block[create:encode] + block[later:]
            yield f"{step}-late-targets", before + late + after, ["viewport encode", "TextureViewId(", "not live"]

    for image in (1, 2, 3):
        registration = log.split(f"viewport registered image=User({image}) ")[1].splitlines()[0]
        group = re.search(GROUP, registration)[0]
        wrong = re.sub(r"^hit compute_pass_set_bind_group 0 \d+ 0$",
                       f"hit compute_pass_set_bind_group 0 {number(group)} 0", log, count=1, flags=re.M)
        yield f"{image}-early-compute", wrong, ["compute slot 0", group, "before creation"]


def real_staging(source):
    """The two default-only source controls must exercise distinct flush paths."""
    for name in ("staging-submit", "staging-defer"):
        log = (source / f"{name}.log").read_text()
        prefix, steps = log.split("step begin 0\n")
        published = prefix.split("PASS startup early lost-paint replay duplicate prepare drops=1\n")[1]
        model = hits(prefix, "queue_write_buffer")[3:6]
        require("PASS viewport capture" in steps and
                hits(published, "queue_validate_write_buffer") == model and
                hits(published, "queue_write_staging_buffer") == [w[:3] for w in model] and
                published.count("wgpu_event=Queue::create_staging_buffer\n") == 3,
                f"{name} did not stage all three model fields")
        reasons = ["total=280 B"]
        for _, buffer, offset, size in model:
            interval = f"[{offset},{offset+size})"
            reasons.append(f"pre-frame staging {raw('Buffer', buffer)} write={interval} "
                           f"overlap={interval} bytes={size}")
        if name == "staging-submit":
            index, = submissions(published)
            require(wait_for(index) in published and
                    published.rindex("hit queue_write_staging_buffer ") < published.index("hit queue_submit ")
                    < published.index(wait_for(index)), "staging submit/wait order")
            reasons.append(f"extra=[{index}]")
        else:
            require(not submissions(published) and not hits(published, "device_poll") and
                    "hit queue_submit " in steps.split("step end 0 ")[0], "expected deferred flush")
        yield name, log, reasons


def main(source, staging):
    output = Path(tempfile.mkdtemp(prefix="mutations-", dir=source))
    print(output, flush=True)
    checker = Path(__file__).with_name("check_viewport.py")
    log = (source / "capture.log").read_text()
    cases = [*regressions(log), *additional(log), *lifecycle(log), *binding_controls(log)]
    cases.extend(registration_controls(log))
    cases.extend(pass_controls(log))
    cases.append(("repeated-sampling", log, []))
    if staging:
        cases.extend(real_staging(source))
    # A bad final control must suppress success for all cases, even capture.
    last = (source / "reupload.log").read_text()
    cases.append(("late-failure", replace(last, "step end 5", "deleted"), ["incomplete sequence"]))
    for name, changed, reasons in cases:
        dest = output / name
        result = run_case(source, dest, checker, changed, "reupload" if name == "late-failure" else "capture")
        if reasons:
            if name == "staging-defer":
                require(b"extra=" not in result.stderr, "unexpected deferred submission")
            require(result.returncode == 1 and not result.stdout and b"PASS" not in result.stderr and
                    not list(dest.glob("*.jsonl")) and
                    all(reason in result.stderr.decode() for reason in reasons), f"wrong rejection for {name}")
        else:
            require(result.returncode == 0 and not result.stderr and
                    b"PASS capture samples=6 relay_bytes=0 reupload_bytes=[0, 0, 0, 0, 0, 0]" in result.stdout,
                    f"false positive for {name}")
            if name == "repeated-sampling":
                rows = [json.loads(line) for line in (dest / "capture.jsonl").read_text().splitlines()]
                require([row["image"] for row in rows] == [1, 2, 1, 3, 3, 3], "missing repeated sample")
                for image in (1, 3):
                    resources = {(row["ui_group"], row["sample_view"], row["sample_texture"])
                                 for row in rows if row["image"] == image}
                    require(len(resources) == 1, f"changed resources for User({image})")
    print(f"PASS {len(cases)} viewport mutations")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--staging" in sys.argv[2:])
