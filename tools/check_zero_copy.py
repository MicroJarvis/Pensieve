"""Verify #100. Exit 0 direct, 1 observed violation, 2 insufficient evidence."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import struct
import sys

from check_deps import require
from check_texture_transfers import API, one, ordered, raw
from zero_copy_trace import PROBES, commands, symbol

BUFFER = r"BufferId\(\d+,\d+\)"
GROUP = r"BindGroupId\(\d+,\d+\)"
TEXTURE = r"TextureId\(\d+,\d+\)"
VIEW = r"TextureViewId\(\d+,\d+\)"
OWNER = r"binding=0x[0-9a-f]+ instance=[0-9a-f]+ adapter=[0-9a-f]+ device=[0-9a-f]+ queue=[0-9a-f]+"
STORAGE = "COPY_SRC | COPY_DST | STORAGE | INDIRECT"
NATIVE = "TEXTURE_BINDING | RENDER_ATTACHMENT"
SCREEN = "COPY_SRC | RENDER_ATTACHMENT"
RELAY = "COPY_DST | TEXTURE_BINDING"
VIEW_DESC = ('TextureViewDescriptor { label: Some("Pensieve final RGBA"), format: Some(Rgba8Unorm), '
             'dimension: Some(D2), usage: Some(TextureUsages(' + NATIVE + ')), aspect: All, '
             'base_mip_level: 0, mip_level_count: Some(1), base_array_layer: 0, array_layer_count: Some(1) }')
EVENTS = {**API, "adapter_request_device": "Adapter::request_device",
          "device_poll": "Device::poll ", "device_create_bind_group": "Device::create_bind_group -> ",
          "compute_pass_dispatch_workgroups": "ComputePass::dispatch ",
          "render_pass_draw": "RenderPass::draw ", "render_pass_draw_indexed": "RenderPass::draw_indexed ",
          "queue_submit": "Queue::submit returned submit index "}


def process(log, *, redundant_binds=0):
    before, run = log.split("(lldb) run\n")
    run, summary = run.split("(lldb) breakpoint list\n")
    require(not re.search(r"^(hit |wgpu_event=|produce |drained )", before + summary, re.M),
            "event outside process")
    require("Traceback" not in log and "error:" not in log and "exited with status = 0" in run,
            "debugger or process failed")
    require([s[7:] for s in before.splitlines() if s.startswith("(lldb) breakpoint ")]
            == list(commands())[:-2], "changed probes")
    hits = Counter(re.findall(r"^hit (\w+)", run, re.M))
    require(hits.keys() <= PROBES.keys(), "unknown breakpoint")
    entries = re.findall(r"^Breakpoint (\d+): where = \S+?\x60(.*?) at .*address = 0x\w+$", before, re.M)
    require(entries == [(str(i), symbol(k)) for i, k in enumerate(PROBES, 1)], "unresolved probe")
    for i, name in enumerate(PROBES, 1):
        n = hits[name]
        header = f"{i}: name = '{symbol(name)}', locations = 1, resolved = 1, hit count = {n}"
        require(summary.splitlines().count(header) == 1, f"inconsistent hit total for {name}")
        one(rf"  {i}\.1: where = \S+?{re.escape(symbol(name))} at .*, resolved, hit count = {n} *", summary)
    require(summary.count("hit count = ") == 2*len(PROBES), "duplicate breakpoint totals")
    for key, event in EVENTS.items():
        require(hits[key] == run.count("wgpu_event=" + event), f"API and LLDB disagree: {key}")
    require(hits["compute_pass_set_bind_group"] + hits["render_pass_set_bind_group"]
            == run.count("wgpu_event=Pass::set_bind_group ") + redundant_binds, "missing bind command")
    return run


def descriptor(size, usage, label="None"):
    return (f"TextureDescriptor {{ label: {label}, size: {(*size, 1)}, mip_level_count: 1, sample_count: 1, "
            f"dimension: D2, format: Rgba8Unorm, usage: TextureUsages({usage}), view_formats: [] }}")


def reference(prefix, size):
    w, h = size
    data = json.loads(one(rf"reference size=UVec2\({w}, {h}\) .* rgba=(\[.*\])", prefix))
    require(len(data) == w*h*4 and all(type(x) in (float, int) and 0 <= x <= 1.0001 for x in data)
            and max(data[::4]) - min(data[::4]) > .1
            and 0 < sum(a > .01 for a in data[3::4]) < w*h, "invalid independent reference")

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    return [min(255, math.floor(f32(f32(x)*255) + .5)) for x in data]


def chart():
    colors = [(.75, 121/255, .125), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0,)*3, (1,)*3,
              (.18,)*3, (.003, .0031308, .004)]

    def gamma(c):
        return 12.92*c if c <= .0031308 else 1.055*c**(1/2.4) - .055

    return [math.floor(c * (1-y/4)*255 + .5) for y in range(5) for x in range(65)
            for c in [*map(gamma, colors[x % 8]), 1]]


def unique(items):
    require(len(items) == len(set(items)), "repeated resource generation")
    return set(items)


def number(label):
    i, epoch = map(int, re.findall(r"\d+", label))
    return (epoch << 32) | i


def check_ui_write(fid, write, model):
    """A UI label cannot exempt a write to resident model bytes."""
    buffer, offset, size = write
    for resource, start, length in model:
        if buffer != resource:
            continue
        first = max(offset, start)
        end = min(offset + size, start + length)
        require(first >= end, f"frame_id={fid} resource_id={buffer} UI/model overlap [{first},{end})")


def startup_transfers(prefix, buffers):
    """Poll callbacks can interleave here. Compare each operation stream independently."""
    writes = re.findall(r"^hit queue_write_buffer \d+ (\d+) (\d+) (\d+)$", prefix, re.M)
    require(len(writes) == prefix.count("hit queue_write_buffer ") and
            all(raw("Buffer", b) in buffers and int(n) > 0 and int(n) % 4 == int(offset) % 4 == 0
                for b, offset, n in writes), "invalid initial upload")
    copies = re.findall(r"^hit command_encoder_copy_buffer_to_buffer (\d+) \d+ (\d+) \d+ 1 (\d+)$",
                        prefix, re.M)
    expected = [(raw("Buffer", src), raw("Buffer", dst), size) for src, dst, size in copies]
    logged = re.findall(rf"^wgpu_event=CommandEncoder::copy_buffer_to_buffer ({BUFFER}) -> "
                        rf"({BUFFER}) Some\((\d+)\)bytes$", prefix, re.M)
    require(expected == logged and len(copies) == prefix.count("hit command_encoder_copy_buffer_to_buffer ")
            and all(a in buffers and b in buffers for a, b, _ in logged), "startup buffer copy")
    mapped = [raw("Buffer", v) for v in re.findall(r"^hit buffer_map_async (\d+)$", prefix, re.M)]
    require(mapped == re.findall(rf"^wgpu_event=Buffer::map_async ({BUFFER}) .*host: Read, .*", prefix, re.M)
            and len(mapped) == prefix.count("hit buffer_map_async ") and set(mapped) <= buffers, "startup maps")
    return dict(startup_upload_bytes=sum(int(w[2]) for w in writes),
                startup_buffer_copy_bytes=sum(int(c[2]) for c in copies), startup_maps=len(mapped))


class Trace:
    """Consume the entire display window without searching ahead for the next frame."""

    def __init__(self, run):
        prefix, body = run.split("\nready case=")
        header, body = body.split("\n", 1)
        self.case, total, last, owner = one(r"(\w+) dispatches=(\d+) submit=(\d+) (" + OWNER + ")", header)
        self.training = self.case in ("direct", "reupload")
        self.owner = one("eframe RenderState Existing (" + OWNER + ")", prefix)
        require(self.owner == owner and 'name: "Apple M5 Max"' in prefix and "backend: Metal" in prefix,
                "owner or backend mismatch")
        ordered(prefix, "init registered GPU " + owner, "import Burn/CubeCL " + owner,
                "compute complete 11^2=121 readback=4 " + owner)
        adapter, device, queue = one(r"existing adapter=.*?id: (AdapterId\(\d+,\d+\)).*?"
                                     r"device=.*?id: (DeviceId\(\d+,\d+\)).*?queue=.*?id: (QueueId\(\d+,\d+\)).*", prefix)
        self.adapter, self.device, self.queue = map(number, (adapter, device, queue))
        require(one(r"hit adapter_request_device (\d+)", prefix) == str(self.adapter), "adapter identity")
        for name, value in re.findall(r"^hit (device_\w+|queue_\w+) (\d+)", prefix, re.M):
            require(int(value) == (self.device if name.startswith("device_") else self.queue),
                    f"different startup owner {name}")
        self.dispatches = int(total)
        self.last = int(last)
        indices = list(map(int, re.findall(r"^wgpu_event=Queue::submit returned submit index (\d+)$", prefix, re.M)))
        require(indices and sorted(set(indices)) == indices and indices[-1] == self.last
                and self.dispatches == prefix.count("wgpu_event=ComputePass::dispatch ") > 0,
                "inconsistent startup counters")
        require(not re.search(r"^hit (queue_write_texture|command_encoder_copy_(?!buffer_to_buffer)|"
                              r"register_native|queue_validate|queue_write_staging)", prefix, re.M),
                "unaccounted startup transfer")
        self.buffers = unique(re.findall(rf"^wgpu_event=Device::create_buffer.* -> ({BUFFER})$", prefix, re.M))
        groups = re.findall(rf"^wgpu_event=Device::create_bind_group -> ({GROUP})$", prefix, re.M)
        self.groups = unique(groups)
        require(len(groups) == prefix.count("hit device_create_bind_group ")
                and len(self.buffers) == prefix.count("hit device_create_buffer "), "missing creation")
        dispatches = re.findall(r"^hit compute_pass_dispatch_workgroups (\d+) (\d+) (\d+)$", prefix, re.M)
        require(len(dispatches) == self.dispatches and dispatches ==
                re.findall(r"^wgpu_event=ComputePass::dispatch \[(\d+), (\d+), (\d+)\]$", prefix, re.M),
                "startup dispatch dimensions")
        self.textures, self.views = set(), {}
        self.uniform, self.vertex, self.index = [
            one(rf'wgpu_event=Device::create_buffer\("egui_{k}_buffer"(?:, mapped_at_creation)?\) -> ({BUFFER})',
                prefix) for k in ("uniform", "vertex", "index")]
        for buffer in (self.uniform, self.vertex, self.index):
            require(raw("Buffer", number(buffer)) == buffer, "invalid UI BufferId")
        self.uniform_group = one(rf'hit device_create_bind_group {self.device} 1 0:0:{number(self.uniform)}:0:0\n'
                                 rf'wgpu_event=Device::create_bind_group -> ({GROUP})', prefix)
        self.scalar = one(rf"viewport input binding=0 offset=0 bytes=4 buffer=.*?id: ({BUFFER}), .*", prefix)
        scalar_group = one(rf"hit device_create_bind_group {self.device} 2 0:0:{number(self.scalar)}:0:4 "
                           rf"1:0:\d+:0:32\nwgpu_event=Device::create_bind_group -> ({GROUP})",
                           prefix.split("compute complete ")[0])
        ordered(prefix, f"-> {scalar_group}\n", f"hit compute_pass_set_bind_group 0 {number(scalar_group)} 0\n",
                "hit compute_pass_dispatch_workgroups 1 1 1\n", "compute complete 11^2=121")
        self.setup = dict(adapter_id=adapter, device_id=device, queue_id=queue, owner=owner,
                          startup_submit=self.last, startup_dispatches=self.dispatches,
                          scalar_group=scalar_group, scalar_buffer=self.scalar,
                          **startup_transfers(prefix, self.buffers))
        self.registrations = {}
        self.rows = {}
        require(prefix.count("hit device_create_texture ") == prefix.count("hit texture_create_view ")
                == prefix.count("hit command_encoder_begin_render_pass ") == int(self.training),
                "unaccounted startup attachment")
        self.model = []
        if self.training:
            self.model_setup(prefix)
        else:
            require(self.dispatches == 1 and self.setup["startup_upload_bytes"] == 36
                    and self.setup["startup_buffer_copy_bytes"] == 4 and self.setup["startup_maps"] == 1
                    and prefix.splitlines()[-1].startswith("viewport input binding=0 "), "chart boundary")
            self.refs = {(65, 5): chart()}
        self.lines, self.pos = body.splitlines(), 0

    def model_setup(self, prefix):
        self.refs = {s: reference(prefix, s) for s in [(17, 13), (65, 31), (32, 32)]}
        require(re.fullmatch(r"reference size=UVec2\(65, 31\) .*\nafter_step .*\n(?:resident buffer=.*\n){3}"
                             rf"hit device_poll {self.device}\n"
                             r"wgpu_event=Device::poll Wait \{ submission_index: None, timeout: Some\(15s\) \}",
                             "\n".join(prefix.splitlines()[-7:])), "gap before first frame")
        self.slices = one(r"after_step model_slices=(.*) distinct=3 delta=3", prefix)
        parts = re.findall(rf"id: ({BUFFER}), .*?size: (\d+), usage: BufferUsages\((.*?)\) \}}, "
                           r"(\d+), (\d+), (\d+)\)", self.slices)
        for buf, cap, usage, start, n, allocation in parts:
            require(buf in self.buffers and usage == STORAGE and int(start)+int(n) <= int(cap),
                    "invalid resident range")
            one(rf"resident buffer=.*id: {re.escape(buf)}, .* capacity={cap} usage=BufferUsages\("
                rf"{re.escape(usage)}\) offset={start} bytes={n}", prefix)
            self.model.append((buf, int(start), int(n)))
        require([s[2] for s in self.model] == [160, 48, 16] and len({s[-1] for s in parts}) == 3,
                "missing resident allocations")
        self.setup.update(model=self.model, allocations=[int(s[-1]) for s in parts])
        self.model_ptr = None
        begin = prefix.index("hit device_create_texture ")
        end = prefix.index("\n", prefix.index("render complete ", begin))
        self.lines, self.pos = prefix[begin:end].splitlines(), 0
        # Reconsume the startup group using the same attachment rules as display frames.
        self.groups.remove(one(rf"wgpu_event=Device::create_bind_group -> ({GROUP})", prefix[begin:end]))
        saved = self.last
        self.last = 0
        self.size = (3, 5)
        self.startup = self.native()
        self.setup["startup_draw"] = self.draw(self.startup, [(self.scalar, 0, 4)])
        self.wait(self.last)
        self.exact("render complete " + self.owner)
        require(self.pos == len(self.lines) and self.last < saved, "startup completion")
        self.last = saved

    def peek(self):
        require(self.pos < len(self.lines), "truncated display")
        return self.lines[self.pos]

    def take(self, pattern):
        line = self.peek()
        match = re.fullmatch(pattern, line)
        require(match, f"event {self.pos}: expected {pattern[:95]}, found {line[:145]}")
        self.pos += 1
        return match.groups()

    def exact(self, line):
        actual = self.peek()
        require(actual == line, f"event {self.pos}: expected {line[:120]}, found {actual[:145]}")
        self.pos += 1

    def submit(self, count=1):
        self.exact(f"hit queue_submit {self.queue} {count}")
        index, = self.take(r"wgpu_event=Queue::submit returned submit index (\d+)")
        require(int(index) > self.last, "submission order")
        self.last = int(index)
        return self.last

    def wait(self, index=None):
        self.exact(f"hit device_poll {self.device}")
        value = "None" if index is None else f"Some({index})"
        self.exact(f"wgpu_event=Device::poll Wait {{ submission_index: {value}, timeout: Some(15s) }}")

    def create(self, label, usage, device=None):
        self.exact(f"hit device_create_texture {device or self.device}")
        desc = descriptor(self.size, usage, f'Some("{label}")')
        self.take(re.escape(f"wgpu_event=Device::create_texture({desc}) -> ") + r"0x[0-9a-f]+")

    def view(self, parent=None):
        value, = self.take(r"hit texture_create_view (\d+)")
        texture = raw("Texture", value)
        view, = self.take(re.escape(f"wgpu_event=Texture::create_view({texture}) -> ") + f"({VIEW})")
        require(view not in self.views and (texture == parent if parent else texture not in self.textures),
                "wrong view parent or duplicate generation")
        self.views[view] = texture
        self.textures.add(texture)
        return view

    def bound(self, prefix, view, usage=NATIVE):
        self.take(re.escape(prefix) + r"TextureView .*?id: " + re.escape(view) + r" .*?id: " +
                  re.escape(self.views[view]) + r", .*?descriptor: " + re.escape(descriptor(self.size, usage)) + r" \} \}")

    def native(self):
        self.create("Pensieve RGBA8", NATIVE)
        view = self.view()
        self.bound(f"viewport create creator=pensieve-gpu desc={VIEW_DESC} native=", view)
        return view

    def group(self):
        count, fields = self.take(rf"hit device_create_bind_group {self.device} (\d+) ([\d: ]+)")
        entries = {}
        for field in fields.split():
            binding, kind, rid, offset, size = map(int, field.split(":"))
            resource = raw({0: "Buffer", 2: "Sampler", 4: "TextureView"}.get(kind, "Invalid"), rid)
            require(kind in (0, 2, 4) and rid > 0 and (kind != 0 or resource in self.buffers),
                    "unresolved binding")
            entries[binding] = (resource, offset, size)
        group, = self.take(rf"wgpu_event=Device::create_bind_group -> ({GROUP})")
        require(len(entries) == int(count) == len(fields.split()) and group not in self.groups,
                "duplicate group or binding")
        self.groups.add(group)
        return group, entries

    def draw(self, view, inputs):
        group, entries = self.group()
        model = len(inputs) == 2
        require(entries == dict(enumerate(inputs, int(model))), "fragment bindings differ from compute output")
        fragment = "splats" if model else "chart"
        self.bound(f"viewport write fragment={fragment} native=", view, NATIVE if self.training else SCREEN)
        self.exact(f"hit command_encoder_begin_render_pass 1 {number(view)}")
        self.exact(f"hit render_pass_set_bind_group 0 {number(group)} 0")
        self.exact("hit render_pass_draw 3 1 0 0")
        self.exact("wgpu_event=Pass::set_bind_group 0 BindGroup with 'compute result' label")
        self.exact("wgpu_event=RenderPass::draw 3 1 0 0")
        self.exact("render begin " + self.owner)
        index = self.submit()
        self.exact(f"render submit=SubmissionIndex {{ index: {index} }}")
        return dict(attachment=view, texture_id=self.views[view], render_group=group,
                    render_submit=index, render_inputs=inputs)

    def allocate(self, name):
        self.exact(f"hit device_create_buffer {self.device}")
        buf, = self.take(rf'wgpu_event=Device::create_buffer\("{name}"\) -> ({BUFFER})')
        require(buf not in self.buffers, "duplicate BufferId")
        self.buffers.add(buf)
        return buf

    def write(self):
        buf, offset, size = self.take(rf"hit queue_write_buffer {self.queue} (\d+) (\d+) (\d+)")
        self.exact("wgpu_event=Queue::write_buffer")
        buf = raw("Buffer", buf)
        require(buf in self.buffers, "write to unknown buffer")
        return buf, int(offset), int(size)

    def screen(self, row):
        self.create("egui offscreen", SCREEN)
        fid = row["frame_id"]
        w, h = self.size
        texture, = self.take(rf"offscreen frame={fid} target=Texture .*?id: ({TEXTURE}), .*descriptor: "
                             + re.escape(descriptor(self.size, SCREEN)) + r" \}")
        require(texture not in self.textures, "screen alias")
        self.textures.add(texture)
        self.exact(f"display begin frame={fid} slot={row['slot']} case={self.case} width={w} height={h} "
                   "scale=1 bg=[0, 0, 0, 0]")
        row["screen"] = texture

    def copy(self, kind, src, dst):
        w, h = self.size
        pitch = (w*4+255)//256*256
        layout = f"0 {(pitch << 32)+1} {(h << 32)+1}"
        a = f"{number(src)}" + (" " + layout if kind.startswith("buffer") else "")
        b = f"{number(dst)}" + (" " + layout if kind.endswith("buffer") else "")
        self.exact(f"hit command_encoder_copy_{kind} {a} {b} {w} {h} 1")
        self.exact(f"wgpu_event=CommandEncoder::copy_{kind} {src} -> {dst} {(w,h,1)}")

    def readback(self, texture):
        buf = self.allocate("diagnostic")
        self.copy("texture_to_buffer", texture, buf)
        index = self.submit()
        self.exact(f"hit buffer_map_async {number(buf)}")
        w, h = self.size
        pitch = (w*4+255)//256*256
        self.exact(f"wgpu_event=Buffer::map_async {buf} offset 0 size Some({pitch*h}) "
                   'op: BufferMapOperation { host: Read, callback: Some("?") }')
        self.wait(index)
        return buf, pitch

    def verify_pixels(self, row):
        fid = row["frame_id"]
        buf, pitch = self.readback(row["screen"])
        w, h = self.size
        reference_bytes = self.refs[self.size]
        worst = [0]*4
        for i in range(w*h):
            expected = reference_bytes[i*4:i*4+4]
            value, error = self.take(re.escape(f"pixel frame={fid} x={i%w} y={i//w} expected={expected} ") +
                                     r"actual=(\[.*?\]) abs=(\[.*?\])")
            actual = json.loads(value)
            require(isinstance(actual, list) and len(actual) == 4 and
                    all(type(c) is int and 0 <= c <= 255 for c in actual), "invalid RGBA8 sample")
            diff = [abs(a-b) for a, b in zip(actual, expected)]
            require(str(diff) == error and max(diff) <= 1, "independent pixel mismatch")
            worst = list(map(max, worst, diff))
        self.exact(f"diagnostic frame={fid} row={w*4} pitch={pitch} pixels={w*h} max_abs={worst}")
        self.exact(f"verified frame={fid} submit={self.last} " + self.owner)
        row.update(diagnostic_buffer=buf, diagnostic_submit=self.last, diagnostic_bytes=4*w*h,
                   pitch=pitch, pixels=w*h, max_abs=worst)

    def sample(self, row, view):
        fid = row["frame_id"]
        if view not in self.registrations:
            self.exact("hit register_native_texture_with_sampler_options")
            group, entries = self.group()
            require(entries.keys() == {0, 1} and entries[0] == (view, 0, 0)
                    and entries[1][0].startswith("SamplerId") and entries[1][1:] == (0, 0),
                    "egui texture binding")
            user = len(self.registrations)
            prefix = one(rf"(viewport registered image=User\({user}\) bind=.*?id: {re.escape(group)} .*?native=).*",
                         self.peek())
            self.bound(prefix, view, NATIVE if self.training else RELAY)
            self.registrations[view] = (user, group)
        user, group = self.registrations[view]
        if fid in (1, 5):
            uniform = self.write()
            require(uniform == (self.uniform, 0, 16), "unexpected uniform")
            check_ui_write(fid, uniform, self.model)
        for buffer, size in [(self.index, 24), (self.vertex, 80)]:
            self.exact(f"hit queue_validate_write_buffer {self.queue} {number(buffer)} 0 {size}")
            self.exact(f"hit queue_write_staging_buffer {self.queue} {number(buffer)} 0")
            check_ui_write(fid, (buffer, 0, size), self.model)
        screen_view = self.view(row["screen"])
        self.exact(f"hit command_encoder_begin_render_pass 1 {number(screen_view)}")
        self.exact(f"hit render_pass_set_bind_group 0 {number(self.uniform_group)} 0")
        self.exact(f"hit render_pass_set_bind_group 1 {number(group)} 0")
        self.exact("hit render_pass_draw_indexed 6 1 0 0 0")
        self.exact("wgpu_event=Pass::set_bind_group 0 BindGroup with 'egui_uniform_bind_group' label")
        self.exact(f"wgpu_event=Pass::set_bind_group 1 BindGroup with 'egui_user_image_{user}' label")
        self.exact("wgpu_event=RenderPass::draw_indexed 6 1 0 0 0")
        self.exact(f"wgpu_event=TextureView::drop {screen_view}")
        index = self.submit()
        tag = "sample" if self.training else "display"
        self.exact(f"{tag} submit=SubmissionIndex {{ index: {index} }} image=User({user}) present=false " + self.owner)
        self.wait(index)
        if self.training:
            self.exact(f"viewport notify generation={row['generation']} event=Release({row['slot']}, {fid})")
            self.exact(f"sampled frame={fid} image=User({user}) " + self.owner)
        else:
            self.exact(f"display end frame={fid} complete unregistered=User({user})")
        row.update(sample_view=view, sample_texture=self.views[view], ui_group=group, user=user,
                   ui_uniform_group=self.uniform_group, screen_view=screen_view, sample_submit=index,
                   ui_upload_bytes=104 + (16 if fid in (1, 5) else 0))
        self.verify_pixels(row)

    def retire(self, views):
        for view in views:
            if view in self.registrations:
                self.exact(f"viewport unregister image=User({self.registrations[view][0]})")
        for view in views:
            texture = self.views[view]
            self.take(r"viewport retire target=Texture .*?id: " + re.escape(texture)
                      + r", .*?descriptor: " + re.escape(descriptor(self.extents[view], NATIVE)) + r" \}")
            self.exact(f"wgpu_event=TextureView::drop {view}")
            self.exact(f"wgpu_event=Texture::destroy {texture}")
            self.exact(f"wgpu_event=Texture::drop {texture}")

    def project(self, fid, uploads):
        if fid in (1, 5):
            self.uniforms = (self.allocate(""), 0, 368)
            require(self.write() == self.uniforms, "projection uniform")
        group, bindings = self.group()
        require(set(bindings) == set(range(8)), "projection layout")
        inputs = [bindings[i] for i in range(8)]
        if fid == 1:
            self.scratch = inputs[4:7]
            require([b[2] for b in self.scratch] == [16, 4, 144], "projection scratch")
            unique([b[0] for b in self.scratch + self.model])
        require(inputs == [*self.model, self.model[2], *self.scratch, self.uniforms], "projection slices")
        expected = [inputs[4]] if fid == 1 else []
        reuploaded = uploads == self.model + expected
        require(reuploaded or uploads == expected, "unexplained upload")
        self.exact(f"hit compute_pass_set_bind_group 0 {number(group)} 0")
        self.exact("hit compute_pass_dispatch_workgroups 1 1 1")
        self.exact("wgpu_event=Pass::set_bind_group 0 BindGroup with '' label")
        self.exact("wgpu_event=ComputePass::dispatch [1, 1, 1]")
        self.dispatches += 1
        index = self.submit()
        fragment = [inputs[6], inputs[0]]
        for i, (buf, offset, length) in enumerate(fragment, 1):
            capacity, = self.take(rf"viewport input binding={i} offset={offset} bytes={length} buffer=.*?id: "
                                  + re.escape(buf) + r", .*?size: (\d+), usage: BufferUsages\("
                                  + re.escape(STORAGE) + r"\) \}")
            require(int(capacity) >= offset+length, "fragment capacity")
        return dict(compute_submit=index, compute_group=group, compute_output=inputs[6],
                    compute_bindings=bindings, dispatches=1, uploads=uploads,
                    parameter_bytes=16*(fid == 1)+368*(fid in (1, 5)),
                    resource_id=self.model[0][0] if reuploaded else None,
                    violation="model_reupload" if reuploaded else None,
                    bytes=sum(x[2] for x in self.model) if reuploaded else 0)

    def produce(self, fid):
        self.exact(f"produce frame={fid}")
        generation, slot = (2 if fid == 5 else 1), int(fid in (2, 3))
        uploads = []
        while self.peek().startswith("hit queue_write_buffer "):
            uploads.append(self.write())
        ptr, = self.take(rf"frame={fid} model=(0x\w+) model_slices=" + re.escape(self.slices) + " distinct=3 delta=0")
        self.model_ptr = self.model_ptr or ptr
        require(self.model_ptr == ptr, "resident identity")
        if fid in (1, 5):
            self.size = (17, 13) if fid == 1 else (65, 31)
            old = self.pair
            self.pair = [self.native(), self.native()]
            for i, view in enumerate(self.pair):
                self.extents[view] = self.size
                self.bound(f"viewport pair generation={generation} slot={i} view=", view)
        if fid == 4:
            self.exact("viewport collect generation=1 event=Release(1, 3) slots=Slots { state: [Free, Free], newest: 3 }")
        view = self.pair[slot]
        fields = f"generation={generation} slot={slot} frame={fid}"
        self.bound("viewport encode " + fields + " view=", view)
        row = self.project(fid, uploads)
        row.update(self.draw(view, [row["compute_output"], self.model[0]]))
        row.update(frame_id=fid, generation=generation, slot=slot, size=self.size)
        row["resource_id"] = row["resource_id"] or row["texture_id"]
        self.rows[fid] = row
        self.exact(f"viewport submitted {fields} index=SubmissionIndex {{ index: {self.last} }}")
        if fid == 5:
            self.retire(old)
        self.wait()
        self.exact("render complete " + self.owner)
        self.exact(f"viewport notify generation={generation} event=Render({slot}, {fid})")
        self.exact(f"produced frame={fid} dispatches=1 submit={self.last} " + self.owner)
        state = f"Reading(1), Ready({fid})" if slot else f"Ready({fid}), Free"
        self.exact(f"viewport collect generation={generation} event=Render({slot}, {fid}) "
                   f"slots=Slots {{ state: [{state}], newest: {fid} }}")
        if fid == 2:
            row.update(superseded_by=3)
            return
        if fid == 3:
            self.exact("superseded frame=2 by=3")
            self.show(self.rows[1])
            self.exact("viewport collect generation=1 event=Release(0, 1) slots=Slots { state: [Free, Ready(3)], newest: 3 }")
        self.exact(f"viewport read {fields}")
        if fid != 1:
            self.show(row)

    def show(self, row):
        self.screen(row)
        self.sample(row, row["attachment"])
        self.exact("wgpu_event=Texture::drop " + row["screen"])

    def relay(self, row):
        src = row["texture_id"]
        via_cpu = self.peek().startswith("hit device_create_buffer ")
        if via_cpu:
            buf, pitch = self.readback(src)
            self.exact(f"wgpu_event=Buffer::unmap {buf}")
            self.take(r"cpu relay buffer=.*?id: " + re.escape(buf) + rf", .* pitch={pitch} bytes=1300")
            row.update(relay_buffer=buf, readback_submit=self.last)
        self.create("relay", RELAY)
        size = 1300
        if self.peek().startswith("hit queue_write_texture "):
            kind = "cpu_roundtrip" if via_cpu else "queue_write_texture"
            value, = self.take(rf"hit queue_write_texture {self.queue} (\d+) {size} 65 5 1")
            dst = raw("Texture", value)
        else:
            require(not via_cpu, "CPU readback without reupload")
            kind = "buffer_relay" if self.peek().startswith("hit device_create_buffer") else "texture_copy"
            if kind == "buffer_relay":
                buf = self.allocate("diagnostic")
                self.copy("texture_to_buffer", src, buf)
                row.update(relay_buffer=buf)
            # Read the destination from the copy, independently matched to the created view below.
            dst = raw("Texture", self.peek().split()[-4])
            self.copy("buffer_to_texture" if kind == "buffer_relay" else "texture_to_texture",
                      row.get("relay_buffer", src), dst)
        if kind in ("cpu_roundtrip", "queue_write_texture"):
            self.exact("wgpu_event=Queue::write_texture")
        self.wait(self.submit(0 if via_cpu else 1))
        view = self.view()
        require(self.views[view] == dst, "wrong relay view parent")
        row.update(violation=kind, resource_id=row.get("relay_buffer", dst), relay_submit=self.last,
                   bytes=size*(2 if "relay_buffer" in row else 1), bytes_per_hop=size)
        self.sample(row, view)
        self.exact(f"wgpu_event=TextureView::drop {view}")
        self.exact(f"wgpu_event=Texture::drop {dst}")

    def control(self):
        self.size = (65, 5)
        self.exact("produce frame=1")
        row = dict(frame_id=1, slot=0, generation=None, size=self.size, dispatches=0)
        self.screen(row)
        self.create("control source", SCREEN)
        view = self.view()
        row.update(self.draw(view, [(self.scalar, 0, 4)]))
        self.wait(self.last)
        self.exact("render complete " + self.owner)
        if self.peek().startswith("hit adapter_request_device"):
            self.exact(f"hit adapter_request_device {self.adapter}")
            self.exact("wgpu_event=Adapter::request_device")
            foreign = one(r"hit device_create_texture (\d+)", self.peek())
            require(int(foreign) != self.device, "expected second device")
            self.create("foreign", "TEXTURE_BINDING", foreign)
            q, texture = self.take(r"foreign rejected frame=1 device=.*?id: " + re.escape(raw("Device", foreign))
                                   + r", .*?queue=.*?id: (QueueId\(\d+,\d+\)), .*?target=.*?id: "
                                   + f"({TEXTURE}), .*descriptor: " + re.escape(descriptor(self.size, "TEXTURE_BINDING"))
                                   + r" \}")
            require(number(q) != self.queue and texture not in self.textures, "foreign identity")
            row.update(violation="second_device", resource_id=texture, foreign_device=raw("Device", foreign),
                       foreign_queue=q, bytes=0)
            self.exact(f"wgpu_event=Texture::drop {texture}")
        else:
            self.relay(row)
        self.exact(f"wgpu_event=TextureView::drop {view}")
        self.exact("wgpu_event=Texture::drop " + row["texture_id"])
        self.exact("wgpu_event=Texture::drop " + row["screen"])
        self.rows[1] = row

    def finish(self):
        if self.training:
            self.pair = []
            self.extents = {self.startup: (3, 5)}
            for fid in range(1, 6):
                self.produce(fid)
            self.retire(self.pair + [self.startup])
            test = "training::probe::evidence::resident"
        else:
            self.control()
            test = "display::controls::relay_frame"
        self.wait()
        self.exact(f"hit device_poll {self.device}")
        self.exact("wgpu_event=Device::poll Poll")
        requests = 1 + int(self.rows[1]["violation"] == "second_device")
        self.exact(f"drained status=QueueEmpty dispatches={self.dispatches} submit={self.last} requests={requests} "
                   + self.owner)
        self.exact(f"test {test} ... ok")
        self.exact("")
        self.take(r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out; finished in [\d.]+s")
        self.exact("")
        pid, = self.take(r"Process (\d+) launched: .*")
        self.exact(f"Process {pid} exited with status = 0 (0x00000000)")
        require(self.pos == len(self.lines), "events after completion")
        for row in self.rows.values():
            if self.case == "reupload":
                require(row["violation"] == "model_reupload", "missing model control")
            row.update(schema=1, case=self.case, setup=self.setup, format="Rgba8Unorm", present=False,
                       usage=NATIVE if self.training else SCREEN, terminal_submit=self.last,
                       terminal_dispatches=self.dispatches, result="reject" if row["violation"] else "pass")
        return list(self.rows.values())


def verify(log):
    try:
        return Trace(process(log)).finish()
    except (KeyError, IndexError, TypeError, OverflowError) as error:
        raise ValueError(f"invalid event field: {error}") from error


if __name__ == "__main__":
    try:
        path, = sys.argv[1:]
        rows = verify(Path(path).read_text())
    except (OSError, ValueError) as error:
        print(json.dumps(dict(result="insufficient", reason=str(error)[:240])), file=sys.stderr)
        sys.exit(2)
    for entry in rows:
        print(json.dumps(entry, sort_keys=True))
    sys.exit(int(any(entry["violation"] for entry in rows)))
