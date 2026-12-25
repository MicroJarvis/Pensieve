#!/usr/bin/env python3
"""Verify arm64 debug display traces, including the three real relay controls."""
import json
from pathlib import Path
import re
import sys

from check_deps import require
from check_model_transfers import checked_run, events

SYMBOLS = """device_create_bind_group register_native_texture_with_sampler_options
command_encoder_begin_render_pass render_pass_set_bind_group device_create_texture
texture_create_view queue_write_texture command_encoder_copy_texture_to_texture
command_encoder_copy_buffer_to_texture command_encoder_copy_texture_to_buffer
device_create_buffer queue_write_buffer queue_validate_write_buffer queue_write_staging_buffer
command_encoder_copy_buffer_to_buffer buffer_map_async""".split()

# For each API with a separate core log, check completeness before interpreting silence.
API = {
    "device_create_texture": "Device::create_texture(",
    "texture_create_view": "Texture::create_view(",
    "queue_write_texture": "Queue::write_texture",
    "device_create_buffer": "Device::create_buffer(",
    "queue_write_buffer": "Queue::write_buffer",
    "buffer_map_async": "Buffer::map_async ",
    **{name: "CommandEncoder::" + name.removeprefix("command_encoder_")
       for name in SYMBOLS if name.startswith("command_encoder_copy_")},
}


def raw(kind, value):
    value = int(value)
    return f"{kind}Id({value & 0xffffffff},{value >> 32})"


def one(pattern, block):
    matches = re.findall("^" + pattern + "$", block, re.M)
    require(len(matches) == 1, f"missing or duplicate {pattern}")
    return matches[0]


def ordered(block, *tokens):
    start = 0
    for token in tokens:
        pos = block.find(token, start)
        require(pos >= 0, f"missing or out of order: {token}")
        start = pos + len(token)


def check_api(block):
    for symbol, event in API.items():
        require(len(re.findall(rf"^hit {symbol}\b", block, re.M)) == block.count("wgpu_event=" + event),
                f"core and debugger disagree on {symbol}")


def check_pixels(block, frame, width, height):
    pitch = (width * 4 + 255) // 256 * 256
    worst = [0] * 4
    pixels = re.findall(r"^pixel frame=(\d+) x=(\d+) y=(\d+) expected=(\[.*?\]) "
                        r"actual=(\[.*?\]) abs=(\[.*?\])$", block, re.M)
    require(len(pixels) == width * height, "missing samples")
    for index, (fid, x, y, ref, value, error) in enumerate(pixels):
        require((int(fid), int(x), int(y)) == (frame, index % width, index // width), "pixel order")
        a, b = json.loads(ref), json.loads(value)
        diff = [abs(i - j) for i, j in zip(a, b, strict=True)]
        require(len(diff) == 4 and diff == json.loads(error) and max(diff) <= 1, "pixel error")
        worst = list(map(max, worst, diff))
    require(f"diagnostic frame={frame} row={width*4} pitch={pitch} pixels={len(pixels)} "
            f"max_abs={worst}\n" in block, "diagnostic mismatch")
    return worst


def verify_frame(chunk, binding, previous):
    block, diagnostic = chunk.split("display end frame=")
    fid, case, w, h, scale = one(r"frame=(\d+) slot=0 case=(\w+) width=(\d+) height=(\d+) scale=(\d+) bg=.*", block)
    frame, width, height, scale = map(int, (fid, w, h, scale))
    size = (width, height, 1)
    require((width, height, scale) == ([(32, 32, 1), (17, 13, 1), (65, 31, 1)][(frame-1) % 3]
            if case == "model" else [(17, 5, 1), (63, 5, 1), (65, 5, 1), (17, 5, 2),
                                     (65, 5, 1), (65, 5, 1), (65, 5, 1)][frame-1]), "fixture shape")
    opaque = frame > 3 if case == "model" else frame not in (1, 3)
    background = [31, 97, 211, 255] if opaque else [0]*4
    require(f"bg={background}\n" in block, "fixture background")
    nbytes = width * height * 4
    check_api(block)
    require("hit buffer_map_async" not in block and "mapped_at_creation" not in block, "mapped in display")
    # Reuse the independent #97 direct/staging commit pairing and BufferId checks.
    buffer_log = re.sub(r"^hit (queue_\w+buffer|command_encoder_copy_buffer_to_buffer)\b",
                        r"probe_\1", block, flags=re.M).replace("hit device_create_buffer\n", "probe_create\n")
    creates, direct, staged, copies = events(buffer_log)
    uploads = [entry[-1] for entry in direct + staged]
    require(not copies and sum(uploads) < nbytes, "possible frame-sized buffer transfer")
    require([s[-1] for s in staged] == [24, 80], "unexpected egui index or vertex writes")
    require(block.count("hit command_encoder_begin_render_pass ") == 2 and
            block.count("wgpu_event=RenderPass::draw") == 2 and
            block.count("wgpu_event=ComputePass::dispatch") == int(case == "model"),
            "extra/missing shading or sampling")
    views = re.findall(r"^hit texture_create_view (\d+)\nwgpu_event=Texture::create_view\("
                       r"(TextureId\(\d+,\d+\))\) -> (TextureViewId\(\d+,\d+\))$", block, re.M)
    require(len(views) == block.count("hit texture_create_view ") and
            all(raw("Texture", v) == texture for v, texture, _ in views), "unknown view parent")
    parents = {view: texture for _, texture, view in views}
    require(len(parents) == len(views), "duplicate generation")
    write_view, src = one(r"viewport write fragment=\w+ .*id: (TextureViewId\(\d+,\d+\)).*"
                          r"id: (TextureId\(\d+,\d+\)).*", block)
    user, group, sample_view, dst = one(
        r"viewport registered image=User\((\d+)\).*id: (BindGroupId\(\d+,\d+\)).*"
        r"id: (TextureViewId\(\d+,\d+\)).*id: (TextureId\(\d+,\d+\)).*", block)
    attachments = [raw("TextureView", v) for v in
                   re.findall(r"^hit command_encoder_begin_render_pass 1 (\d+)$", block, re.M)]
    require(block.count("hit register_native_texture_with_sampler_options\n") == 1
            and block.count("hit device_create_bind_group ") == 1
            and block.count("hit render_pass_set_bind_group ") == 3, "extra binding")
    require(len(attachments) == 2 and attachments[0] == write_view and
            parents[write_view] == src and parents[sample_view] == dst, "attachment mismatch")
    screen = parents[attachments[1]]
    require(screen not in (src, dst), "UI output alias")
    # wgpu-core BindingResource::TextureView discriminant 4 at entry zero.
    registered = one(r"hit device_create_bind_group 2 4 (\d+)", block)
    sampled = one(r"hit render_pass_set_bind_group 1 (\d+)", block)
    require(raw("TextureView", registered) == sample_view and raw("BindGroup", sampled) == group,
            "egui registered view or draw binding differs")
    render = int(one(r"render submit=SubmissionIndex \{ index: (\d+) \}", block))
    display = int(one(rf"display submit=SubmissionIndex \{{ index: (\d+) \}} image=User\({user}\) "
                      rf"present=false {re.escape(binding)}", block))
    event = "sampled" if case == "model" else "unregistered"
    require(previous < render < display and diagnostic.startswith(f"{frame} complete {event}=User({user})\n"),
            "submission or completion mismatch")
    ordered(block, "viewport write ", "hit command_encoder_begin_render_pass ", "RenderPass::draw 3 1 0 0",
            f"Queue::submit returned submit index {render}\n", "render complete " + binding,
            "hit register_native_texture_with_sampler_options\n",
            f"hit device_create_bind_group 2 4 {registered}\nwgpu_event=Device::create_bind_group -> {group}\n",
            "viewport registered ", "hit command_encoder_begin_render_pass ",
            f"hit render_pass_set_bind_group 1 {sampled}\n",
            f"Pass::set_bind_group 1 BindGroup with 'egui_user_image_{user}' label",
            "RenderPass::draw_indexed 6 1 0 0 0", f"Queue::submit returned submit index {display}\n")
    require("Texture::destroy" not in block and "Texture::drop" not in block, "early release")
    # Classify actual operations before consulting which negative control was requested.
    transfers = re.findall(r"^wgpu_event=CommandEncoder::copy_(\w+) (\w+Id\(\d+,\d+\)) -> "
                           r"(\w+Id\(\d+,\d+\)) (\(.*\))$", block, re.M)
    writes = re.findall(r"^hit queue_write_texture (\d+) (\d+)$", block, re.M)
    require(len(transfers) == block.count("hit command_encoder_copy_") and
            len(writes) == block.count("hit queue_write_texture"), "undecoded transfer")
    if transfers or writes:
        require(src != dst and len(views) == 3 and block.count("hit device_create_texture ") == 2,
                "invalid relay topology")
        if writes:
            require(not transfers and len(writes) == 1 and raw("Texture", writes[0][0]) == dst
                    and int(writes[0][1]) == nbytes, "unexpected upload")
            verdict = "reject write"
        elif transfers == [("texture_to_texture", src, dst, str(size))]:
            verdict = "reject texture"
        else:
            buf = transfers[0][2]
            require(transfers == [("texture_to_buffer", src, buf, str(size)),
                                  ("buffer_to_texture", buf, dst, str(size))]
                    and buf.startswith("BufferId"), "unexpected relay")
            verdict = "reject buffer"
    else:
        require((src, write_view) == (dst, sample_view), "sampling a different image")
        slots = 2 if case == "model" else 1
        descriptor = (f"size: {size}, mip_level_count: 1, sample_count: 1, dimension: D2, "
                      "format: Rgba8Unorm, usage: TextureUsages(TEXTURE_BINDING | RENDER_ATTACHMENT), "
                      "view_formats: []")
        require(len(views) == len(set(parents.values())) == slots + 1
                and block.count("hit device_create_texture ") == slots
                and sum(descriptor in line for line in block.splitlines()
                        if line.startswith("wgpu_event=Device::create_texture(")) == slots,
                "unexpected texture creation")
        if case == "model":
            pair = re.findall(rf"^viewport pair generation={frame} slot=(\d+) .*id: (TextureViewId\(\d+,\d+\)).*"
                              r"id: (TextureId\(\d+,\d+\))", block, re.M)
            require(pair == [(str(i), v, t) for i, (_, t, v) in enumerate(views[:2])]
                    and views[0][2] == write_view and views[2][2] == attachments[1],
                    "double buffer or screen identity changed")
            ordered(block, f"viewport encode generation={frame} slot=0 frame={frame} ",
                    "viewport write ", f"viewport notify generation={frame} event=Render(0, {frame})",
                    f"viewport read generation={frame} slot=0 frame={frame}",
                    "viewport registered ", f"viewport notify generation={frame} event=Release(0, {frame})")
            require(diagnostic.count("viewport unregister image=") == 1, "unregister count")
            ordered(diagnostic, "diagnostic frame=", f"viewport unregister image=User({user})",
                    f"Texture::destroy {src}", f"Texture::destroy {views[1][1]}")
        else:
            ordered(diagnostic, "diagnostic frame=", f"Texture::destroy {src}")
        verdict = "pass"
    require(verdict == ("pass" if case in ("chart", "model") else "reject " + case),
            f"frame {frame} {src} -> {dst}: {verdict} unexpected for {case}")
    out_w, out_h = width * scale, height * scale
    ordered(diagnostic, "hit command_encoder_copy_texture_to_buffer\n",
            f"CommandEncoder::copy_texture_to_buffer {screen} -> ",
            "hit buffer_map_async ", "pixel frame=")
    readback = one(r"wgpu_event=CommandEncoder::copy_texture_to_buffer (TextureId\(\d+,\d+\)) -> "
                   r"(BufferId\(\d+,\d+\)) (\(.*\))", diagnostic)
    mapped = one(r"hit buffer_map_async (\d+)", diagnostic)
    require(readback == (screen, raw("Buffer", mapped), str((out_w, out_h, 1))),
            "diagnostic source, destination or extent mismatch")
    worst = check_pixels(diagnostic, frame, out_w, out_h)
    return dict(frame=frame, case=case, size=size, scale=scale, source=src, attachment=write_view,
                sampled=sample_view, destination=dst, group=group, user=int(user), screen=screen,
                render=render, display=display, result=verdict, transfers=transfers,
                copy_bytes=nbytes*len(transfers), write_bytes=nbytes*len(writes),
                buffer_creates=len(creates), buffer_writes=uploads,
                diagnostic_bytes=out_w*out_h*4, max_abs=worst)


def check(log, training):
    run = checked_run(log, {key: key for key in SYMBOLS}, "hit ")
    check_api(run)
    require(("native_training ... ok" if training else "native_chart ... ok") in run
            and run.count("wgpu_event=Adapter::request_device") == 1 and "backend: Metal" in run,
            "incomplete Metal run")
    binding = one(r"eframe RenderState Existing (binding=.*)", run)
    ordered(run, "init registered GPU " + binding, "import Burn/CubeCL " + binding)
    chunks = run.split("display begin ")[1:]
    expected = ["model"]*6 if training else ["chart"]*4 + ["texture", "buffer", "write"]
    require(len(chunks) == len(expected), "missing frame")
    devices = re.findall(r"^hit device_create_texture (\d+)$", run, re.M)
    require(len(devices) == (19 if training else 17) and len(set(devices)) == 1,
            "unexpected texture allocation or device")
    require(run.count("hit command_encoder_copy_texture_to_buffer\n") == (6 if training else 8)
            and run.count("hit command_encoder_copy_texture_to_texture\n") == int(not training)
            and run.count("hit command_encoder_copy_buffer_to_texture\n") == int(not training)
            and run.count("hit queue_write_texture ") == int(not training),
            "texture transfer outside the measured cases")
    last = 0
    for i, (chunk, case) in enumerate(zip(chunks, expected), 1):
        row = verify_frame(chunk, binding, last)
        require(row["frame"] == i and row["case"] == case, "unexpected sequence")
        last = row["display"]
        yield row


if __name__ == "__main__":
    chart, model = sys.argv[1:]
    for item in [*check(Path(chart).read_text(), False), *check(Path(model).read_text(), True)]:
        print(json.dumps(item))
