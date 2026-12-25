"""Replay #114 handles and per-pass state in the pinned LLDB/wgpu-core trace."""
from collections import deque
import re

from check_deps import require
from check_texture_transfers import raw
from check_zero_copy import BUFFER, GROUP, TEXTURE, VIEW, number

FONT = "egui_texid_Managed(0)"
UNIFORM = "egui_uniform_bind_group"


class Pass:
    """LLDB records commands first. Core replays the pass with redundant binds elided."""

    def __init__(self, kind, label, draws, target=None, uniform=None):
        self.kind = kind
        self.label = label
        self.target = target
        self.expected = deque(draws)
        self.remaining = deque()
        if uniform is not None:
            self.remaining.append((0, uniform))
            self.remaining.extend((1, groups[1]) for _, groups in draws)
        elif draws:
            self.remaining.extend(enumerate(draws[0][1]))
        self.native = {}
        self.binds = []
        self.draws = deque()
        self.encoding = False
        self.core = {}
        self.core_binds = []
        self.pipeline = None

    def bind(self, kind, slot, group, offsets, labels):
        require(not self.encoding and kind == self.kind and offsets == 0,
                f"invalid {kind} bind in {self.kind} pass")
        label = labels[group]
        require(self.remaining and self.remaining.popleft() == (slot, group),
                f"{kind} unexpected slot {slot} {raw('BindGroup', group)} {label!r}")
        if self.native.get(slot) == group:
            require(slot == 1 and label == FONT, f"unexpected redundant slot {slot} {label}")
        else:
            self.binds.append((slot, label))
        self.native[slot] = group

    def record(self, op, args, labels):
        require(not self.encoding and self.expected, f"unexpected LLDB {op} in {self.label} pass")
        want, groups = self.expected.popleft()
        require(op == want and self.native == dict(enumerate(groups)),
                f"LLDB {op} slots {self.native}, expected {want} groups {groups}")
        # The pass retains a reference. CubeCL can drop the external handle
        # immediately after set_bind_group, before dispatch and core replay.
        self.draws.append((op, args, {slot: labels[g] for slot, g in self.native.items()}))

    def replay(self, event):
        if event.startswith("Begin encoding "):
            require(not self.encoding and not self.remaining and not self.expected and
                    event == f"Begin encoding {self.kind} pass with '{self.label}' label",
                    f"unexpected {event}, expected {self.kind} '{self.label}'")
            self.encoding = True
            return
        require(self.encoding, f"core command outside encoding: {event}")
        if event.startswith("Pass::set_bind_group "):
            match = re.fullmatch(r"Pass::set_bind_group (\d+) BindGroup with '([^']*)' label", event)
            require(match, f"malformed {event}")
            slot, label = int(match[1]), match[2]
            self.core[slot] = label
            self.core_binds.append((slot, label))
        elif event.startswith("RenderPass::set_pipeline "):
            expected = {"": "egui_pipeline", "preview": "preview", "PLY viewport": "PLY footprints"}
            require(self.kind == "render" and self.pipeline is None and
                    event == f"RenderPass::set_pipeline RenderPipeline with '{expected[self.label]}' label",
                    f"wrong pipeline {event}")
            self.pipeline = event
        elif event.startswith("Finished encoding "):
            require(event == f"Finished encoding {self.kind} pass (success)" and not self.draws,
                    f"premature or mismatched {event}")
            require(self.binds == self.core_binds, f"core binds {self.core_binds}, LLDB {self.binds}")
            return True
        else:
            require(self.kind == "compute" or self.pipeline, f"no render pipeline for {event}")
            require(self.draws, f"extra core command {event}")
            op, args, slots = self.draws.popleft()
            require(event == f"{op} {args}", f"core {event}, LLDB {op} {args}")
            for slot in slots.keys() | self.core.keys():
                require(self.core.get(slot) == slots.get(slot),
                        f"{event} effective slot {slot} core {self.core.get(slot)!r}, LLDB {slots.get(slot)!r}")


def plan(groups, registered, pairs, screens, uniform, font, frames, startup):
    """Declare the expected draws independently of either bind stream."""
    labels = {uniform: UNIFORM, font: FONT}
    images = {}
    for image, (group, _, _) in registered.items():
        images[image] = group
        labels[group] = f"egui_user_image_{image}"
    result, params = startup
    initial = [(0, 0, result, 0, 4), (1, 0, params, 0, 32)]
    compute, = [g for g, entries in groups.items() if entries == initial]
    preview, = [g for g, entries in groups.items() if entries == initial[:1]]
    labels.update({compute: "", preview: "compute result"})
    projections = deque(g for g, entries in groups.items() if len(entries) == 8)
    fragments = deque(g for g, entries in groups.items() if len(entries) == 1 and entries[0][-1] == 180)
    outputs = deque(screens)

    def ui(*textures):
        return Pass("render", "", [("RenderPass::draw_indexed", [uniform, t]) for t in textures],
                    outputs.popleft(), uniform)

    def dispatch(group):
        return Pass("compute", "", [("ComputePass::dispatch", [group])])

    passes = deque([dispatch(compute), Pass("render", "preview", [("RenderPass::draw", [preview])],
                                           registered[0][1]), ui(), ui(font, images[0])])
    for step, (_, gen, slot, image) in enumerate(frames):
        if step < 4:
            draws = []
            if step != 1:
                projection, fragment = projections.popleft(), fragments.popleft()
                labels[projection], labels[fragment] = "", "PLY projection"
                passes.append(dispatch(projection))
                draws.append(("RenderPass::draw", [fragment]))
            passes.append(Pass("render", "PLY viewport", draws, pairs[gen, slot][0]))
            passes.append(ui(font))
        passes.append(ui(font, font, images[image], *([font] if step == 4 else [])))
    require(not projections and not fragments and not outputs and groups.keys() == labels.keys(),
            "unexpected pass resources")
    return passes, labels


class Resources:
    def __init__(self, run):
        buffers = re.findall(rf"^wgpu_event=Device::create_buffer\(.* -> ({BUFFER})$", run, re.M)
        self.declared = {number(b) for b in buffers}
        require(len(buffers) == len(self.declared), "duplicate buffer creation")
        self.written = set()
        self.groups = set()
        self.views = {}
        self.textures = set()
        self.seen = set()
        self.retired = set()
        self.pending = None
        self.native = set()
        self.declared_views = set()
        self.pairs = {}
        self.screens = set()
        self.samplers = set()
        self.buffers = set()

    def texture(self, texture, relay=False):
        # Core prints a pointer on allocation. Join the descriptor to the
        # first ID at create_view (or at the control-only copy destination).
        require(self.pending and (('Some("independent UI")' in self.pending and
                                   "COPY_DST | TEXTURE_BINDING" in self.pending) == relay),
                f"{texture} missing texture allocation")
        require(texture not in self.seen, f"duplicate {texture}")
        if 'Some("Pensieve RGBA8")' in self.pending:
            self.native.add(texture)
        self.textures.add(texture)
        self.seen.add(texture)
        self.pending = None

    def check_view(self, view, texture=None):
        parent = self.views.get(view)
        require(parent in self.textures and parent not in self.retired and
                (texture is None or parent == texture),
                f"{view} not live or wrong parent {parent}, expected {texture}")

    def event(self, line, previous, groups):
        if line.startswith("wgpu_event=Device::create_texture("):
            require(previous.startswith("hit device_create_texture ") and not self.pending,
                    "unpaired texture allocation")
            self.pending = line
        elif line.startswith("wgpu_event=Texture::create_view("):
            texture, view = re.findall(rf"^wgpu_event=Texture::create_view\(({TEXTURE})\) -> ({VIEW})$", line)[0]
            require(previous == f"hit texture_create_view {number(texture)}", f"unpaired {view} for {texture}")
            self.texture(texture)
            self.views[view] = texture
        elif line.startswith("hit command_encoder_copy_texture_to_texture "):
            src, dst = [raw("Texture", t) for t in line.split()[2:4]]
            require(src in self.textures and src not in self.retired, f"copy from inactive {src}")
            self.texture(dst, relay=True)
        elif line.startswith("hit queue_write_texture "):
            texture = raw("Texture", line.split()[3])
            require(texture in self.textures and texture not in self.retired, f"write to inactive {texture}")
        elif line.startswith("wgpu_event=Device::create_buffer("):
            require(previous.startswith("hit device_create_buffer "), f"unpaired {line}")
            self.buffers.add(number(line.split()[-1]))
        elif line.startswith("hit queue_write_buffer "):
            buffer, offset, length = map(int, line.split()[3:])
            if buffer in self.declared:
                require(buffer in self.buffers, f"write to inactive {raw('Buffer', buffer)}")
            self.written.add((buffer, offset, length))
        elif line.startswith(("hit queue_validate_write_buffer ", "hit queue_write_staging_buffer ")):
            buffer = int(line.split()[3])
            require(buffer in self.buffers, f"staging to inactive {raw('Buffer', buffer)}")
        elif line.startswith("wgpu_event=Buffer::drop "):
            self.buffers.remove(number(line.split()[-1]))
        elif line.startswith("wgpu_event=Device::create_sampler -> "):
            self.samplers.add(number(line.split()[-1]))
        elif line.startswith("wgpu_event=Sampler::drop "):
            self.samplers.remove(number(line.split()[-1]))
        elif line.startswith("wgpu_event=Device::create_bind_group -> "):
            group = number(line.split()[-1])
            require(previous.startswith("hit device_create_bind_group "), f"unpaired {line}")
            require(group not in self.groups, f"duplicate {line}")
            for binding, kind, resource, offset, length in groups[group]:
                if kind == 0:
                    # An external camera range can only be evidenced by its
                    # exact write. Never substitute a write for a declared ID.
                    external = (binding == 7 and length == 368 and resource not in self.declared and
                                (resource, offset, length) in self.written)
                    require(resource in self.buffers or external, f"inactive {raw('Buffer', resource)} in {line}")
                elif kind == 2:
                    require(resource in self.samplers, f"inactive {raw('Sampler', resource)} in {line}")
                elif kind == 4:
                    self.check_view(raw("TextureView", resource))
            self.groups.add(group)
        elif line.startswith("wgpu_event=BindGroup::drop "):
            group = number(line.split()[-1])
            require(line.split()[-1] == raw("BindGroup", group) and group in self.groups,
                    f"drop of inactive {raw('BindGroup', group)}")
            self.groups.remove(group)
        elif line.startswith(("viewport create ", "viewport write ", "viewport pair ", "viewport encode ",
                              "viewport registered ", "model attachment ", "screen view=")):
            view, texture = re.findall(rf"({VIEW}).*?({TEXTURE})", line)[0]
            self.check_view(view, texture)
            if line.startswith("screen view="):
                require(texture not in self.native and view not in self.screens, f"invalid UI target {view}")
                self.screens.add(view)
            else:
                require(texture in self.native, f"not a viewport texture {texture}")
                if line.startswith("viewport create "):
                    require(view not in self.declared_views, f"duplicate declaration {view}")
                    self.declared_views.add(view)
                else:
                    require(view in self.declared_views, f"use before viewport create {view}")
            if line.startswith(("viewport pair ", "viewport encode ")):
                generation, slot = re.findall(r"generation=(\d+) slot=(\d+)", line)[0]
                key = (generation, slot)
                if line.startswith("viewport pair "):
                    require(key not in self.pairs, f"duplicate pair {key}")
                    self.pairs[key] = view
                else:
                    require(self.pairs.get(key) == view and (generation, "1") in self.pairs,
                            f"encode {key} {view} before pairing both targets")
            if line.startswith("viewport registered "):
                group = re.findall(GROUP, line)[0]
                require(number(group) in self.groups, f"register inactive {group}")
        elif line.startswith("viewport retire "):
            texture = re.findall(TEXTURE, line)[0]
            require(texture in self.native and texture in self.views.values() and texture not in self.retired,
                    f"invalid retire {texture}")
            self.retired.add(texture)
        elif line.startswith("wgpu_event=TextureView::drop "):
            view = line.split()[-1]
            require(view in self.views, f"drop of inactive {view}")
            del self.views[view]
        elif line.startswith("wgpu_event=Texture::destroy "):
            texture = line.split()[-1]
            require(texture in self.retired and texture not in self.views.values(), f"invalid destroy {texture}")
            self.retired.remove(texture)
            self.native.remove(texture)
        elif line.startswith("wgpu_event=Texture::drop "):
            texture = line.split()[-1]
            require(texture in self.textures and texture not in self.views.values() and texture not in self.native,
                    f"invalid drop {texture}")
            self.textures.remove(texture)


def check_passes(run, groups, registered, pairs, uniform, font, frames, startup, first_line):
    screens = re.findall(rf"^screen view=.*?id: ({VIEW})", run, re.M)
    passes, labels = plan(groups, registered, pairs, screens, uniform, font, frames, startup)
    resources = Resources(run)
    active = None
    previous = ""
    for lineno, line in enumerate(run.splitlines(), first_line):
        try:
            resources.event(line, previous, groups)
            previous = line
            if line.startswith(("hit command_encoder_begin_render_pass ", "hit compute_pass_set_bind_group ")):
                require(active is None and passes, f"unexpected pass at {line}")
                active = passes.popleft()
                if line.startswith("hit command_encoder"):
                    view = raw("TextureView", line.split()[3])
                    require(view == active.target, f"attachment {view}, expected {active.target}")
                    resources.check_view(view)
                    if not active.label:
                        require(view in resources.screens, f"UI pass before {view} declaration")
                else:
                    require(active.kind == "compute", "unexpected compute pass")
            if line.startswith(("hit compute_pass_", "hit render_pass_")):
                require(active is not None, f"outside pass: {line}")
                _, command, *args = line.split()
                kind, op = command.split("_pass_")
                if op == "set_bind_group":
                    slot, group, offsets = map(int, args)
                    require(group in resources.groups, f"{kind} slot {slot} {raw('BindGroup', group)} "
                            "bound before creation or after drop")
                    active.bind(kind, slot, group, offsets, labels)
                elif kind == "compute":
                    active.record("ComputePass::dispatch", str(list(map(int, args))), labels)
                else:
                    active.record("RenderPass::" + op, " ".join(args), labels)
            if line.startswith(("wgpu_event=Begin encoding ", "wgpu_event=Pass::set_bind_group ",
                                "wgpu_event=ComputePass::dispatch ", "wgpu_event=RenderPass::set_pipeline ",
                                "wgpu_event=RenderPass::draw",
                                "wgpu_event=Finished encoding ")):
                require(active is not None, f"outside LLDB pass: {line}")
                if active.replay(line.removeprefix("wgpu_event=")):
                    active = None
            if active and active.target:
                resources.check_view(active.target)
                if active.label == "":
                    for group in active.native.values():
                        require(group in resources.groups, f"UI dropped {raw('BindGroup', group)} during pass")
            if line.startswith(("hit queue_submit ", "step begin ", "step end ")):
                require(active is None, f"pass still open at {line}")
        except (ValueError, IndexError, KeyError) as error:
            raise ValueError(f"trace line {lineno} {line[:48]}: {error}") from error
    require(not active and not passes, "missing or unfinished pass")
    require(not (resources.groups or resources.views or resources.textures or resources.pending or resources.samplers),
            "incomplete resource lifetimes")
