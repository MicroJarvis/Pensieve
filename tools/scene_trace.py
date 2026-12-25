"""Replay the ordered Metal evidence emitted by the #116 Studio scene probe."""
from itertools import product
import re

from check_deps import require
from check_zero_copy import BUFFER, GROUP, NATIVE, OWNER, SCREEN, TEXTURE, VIEW, VIEW_DESC, descriptor

ADAPTER = ('AdapterInfo { name: "Apple M5 Max", vendor: 0, device: 0, device_type: IntegratedGpu, '
           'device_pci_bus_id: "", driver: "", driver_info: "", backend: Metal, subgroup_min_size: 4, '
           'subgroup_max_size: 64, transient_saves_memory: Some(true), limit_bucket: None }')
SUBMIT = "Queue::submit"
RETURN = SUBMIT + " returned submit index "
CALLBACK = "Queue::on_submitted_work_done"
WAIT = "Device::poll Wait"
MAINTAIN = "Device::maintain: waiting for submission index "
FINISH = "Finished encoding render pass (success)"
CORE = 'context: ContextWgpuCore { type: "Native" }, id: '
WGPU = (
    "Instance::", "Found ", "* Adapter", "Request adapter", "Adapter::request", "Adapter::create",
    "Created Device", "Created Queue", "Adapter Adapter", "Device::create_texture",
    "Texture::", "TextureView::", "Device::create_bind_group ->", "BindGroup::drop",
    "Destroy raw BindGroup with 'egui_user_image", "Begin encoding", "Finished encoding",
    "Pass::", "ComputePass::dispatch", "RenderPass::draw", "RenderPass::set_pipeline",
    "RenderPass::set_index", "RenderPass::set_vertex", SUBMIT, CALLBACK, WAIT, "Device::maintain:",
    'Device::create_buffer("diagnostic', "CommandEncoder::copy", "Buffer::map_async",
    "Buffer::get_mapped_range",
)


def wait(index):
    return f"{WAIT} {{ submission_index: Some({index}), timeout: Some(15s) }}"


def buffer_record(prefix, size):
    return (re.escape(f"{prefix} offset=0 bytes={size} buffer=Buffer {{ inner: Core(CoreBuffer {{ " + CORE)
            + f"({BUFFER})" + re.escape(", error_sink: Mutex { data: ErrorSink } }), map_context: Mutex "
            "{ data: MapContext { mapped_range: None, sub_ranges: [] } }, size: ")
            + r"[1-9][0-9]*" + re.escape(", usage: BufferUsages(COPY_SRC | COPY_DST | STORAGE | INDIRECT) }"))


def view_record(texture, view, desc):
    return ("TextureView { inner: Core(CoreTextureView { " + CORE + view + " }), texture: Texture { "
            "inner: Core(CoreTexture { " + CORE + texture + ", error_sink: Mutex { data: ErrorSink } }), "
            "descriptor: " + desc + " } }")


def events(trace):
    """Keep every scene marker and relevant API call, including malformed and surplus calls."""
    require(trace.endswith("\n") and "panicked" not in trace, "missing or truncated Metal run")
    last = 0
    for number, line in enumerate(trace.splitlines(), 1):
        if line.startswith("wgpu_event="):
            line = line.removeprefix("wgpu_event=")
            if not line.startswith(WGPU):
                continue
        else:
            require(line and not line.startswith(WGPU), f"invalid Metal channel at line {number}")
        if line.startswith(RETURN):
            index = line[len(RETURN):]
            require(re.fullmatch("[1-9][0-9]{0,19}", index) and last < int(index) < 2**64,
                    f"invalid submission order at line {number}")
            last = int(index)
        # A concurrent upload can hold the debug error sink. This field carries no ID.
        yield line.replace("error_sink: Mutex { data: <locked> }", "error_sink: Mutex { data: ErrorSink }")


class SceneTrace:
    def __init__(self, trace):
        self.lines = list(events(trace))
        self.pos = 0
        self.ids = set()
        self.images = []
        self.groups = {}
        self.previous = None

    def peek(self):
        return self.lines[self.pos] if self.pos < len(self.lines) else "<end>"

    def expect(self, value):
        actual = self.peek()
        if actual != value:
            mismatch = next((i for i, (x, y) in enumerate(zip(actual, value)) if x != y),
                            min(len(actual), len(value)))
            start = 0 if mismatch < 90 else mismatch - 30
            raise ValueError(f"event {self.pos} expected {value[start:start+100]}, got {actual[start:start+100]}")
        self.pos += 1

    def take(self, pattern):
        match = re.fullmatch(pattern, self.peek())
        require(match, f"event {self.pos} expected {pattern[:80]}, got {self.peek()[:100]}")
        self.pos += 1
        return match.groups()

    def fresh(self, *ids):
        for key in ids:
            require(key not in self.ids, f"reused resource {key}")
            self.ids.add(key)

    def group(self):
        group, = self.take(rf"Device::create_bind_group -> ({GROUP})")
        self.fresh(group)
        return group

    def transient_group(self):
        group = self.group()
        self.expect("BindGroup::drop " + group)

    def device(self):
        self.expect("Instance::new: backend Vulkan not requested")
        self.expect("Instance::new: created Metal backend")
        self.expect("Instance::request_adapter")
        self.expect("Found 1 compatible adapters. Sorted by preference:")
        self.expect("* " + ADAPTER)
        self.expect("Request adapter result " + ADAPTER)
        self.expect("Adapter::request_device")
        self.expect("Adapter::create_device")
        self.take(r"Created Device DeviceId\(\d+,\d+\)")
        self.queue, = self.take(r"Created Queue (QueueId\(\d+,\d+\))")
        self.owner, = self.take(f"trusted request ({OWNER})")
        self.expect("adapter=" + ADAPTER)
        self.expect("Instance::enumerate_adapters")
        self.expect("Adapter " + ADAPTER)
        self.take(rf"Buffer::get_mapped_range {BUFFER} offset 0 size Some\(16\)")
        self.uniform = self.group()
        self.expect("init registered GPU " + self.owner)
        self.expect("adapter_info=" + ADAPTER)
        self.expect("import Burn/CubeCL " + self.owner)
        self.take(r"device=Wgpu\(WgpuDevice \{ kind: Existing\(\d+\), backend: Auto \}\) service=ServiceId "
                  r"\{ device: DeviceId \{ type_id: \d+, index_id: \d+ \}, service: TypeId\(0x[0-9a-f]+\) \}")

    def submit(self, callbacks=0):
        self.expect(SUBMIT)
        index, = self.take(RETURN + "([0-9]+)")
        self.last = index
        for _ in range(callbacks):
            self.expect(CALLBACK + " " + self.queue)
            self.expect(CALLBACK)
        return index

    def waited(self, index):
        self.expect(wait(index))
        self.expect(MAINTAIN + index)

    def idle(self):
        self.expect(WAIT + " { submission_index: None, timeout: Some(15s) }")
        self.expect(MAINTAIN + self.last)

    def mapping(self, buffer, size):
        region = f"{buffer} offset 0 size Some({size})"
        self.expect("Buffer::map_async " + region + ' op: BufferMapOperation { host: Read, callback: Some("?") }')
        return "Buffer::get_mapped_range " + region

    def diagnostic(self, size, source=None):
        src, dest = self.take(rf"CommandEncoder::copy_buffer_to_buffer ({BUFFER}) -> ({BUFFER}) Some\({size}\)bytes")
        require(src != dest and (source is None or source == src), "wrong diagnostic source")
        index = self.submit()
        mapped = self.mapping(dest, 16384)
        # The CubeCL poller can wake more than once, even across get_mapped_range.
        poll = WAIT + " { submission_index: None, timeout: Some(1s) }"
        waits = 0
        reads = 0
        while self.peek() in (poll, MAINTAIN + index, mapped):
            current = self.peek()
            self.expect(current)
            if current == mapped:
                reads += 1
            else:
                waits += 1 if current == poll else -1
                require(0 <= waits <= 1, "unpaired diagnostic wait")
        require(waits == 0 and reads == 1, "missing or duplicate diagnostic mapping")
        return src

    def texture(self, size, usage, label):
        desc = descriptor(size, usage, f'Some("{label}")')
        if label == "egui_texid_Managed(0)":
            desc = desc.replace("view_formats: []", "view_formats: [Rgba8Unorm]")
        self.take(re.escape("Device::create_texture(" + desc + ") -> ") + "0x[0-9a-f]+")
        tex, view = self.take(rf"Texture::create_view\(({TEXTURE})\) -> ({VIEW})")
        self.fresh(tex, view)
        return tex, view, view_record(tex, view, descriptor(size, usage))

    def create(self, size):
        resource = self.texture(size, NATIVE, "Pensieve RGBA8")
        self.expect(f"viewport create creator=pensieve-gpu desc={VIEW_DESC} native=" + resource[2])
        self.images.append(resource)

    def register(self, image):
        group = self.group()
        bind = "BindGroup { inner: Core(CoreBindGroup { " + CORE + group + " }) }"
        self.expect(f"viewport registered image=User({image}) bind={bind} native=" + self.images[image][2])
        self.groups[image] = group

    def bind(self, slot, name):
        self.expect(f"Pass::set_bind_group {slot} BindGroup with '{name}' label")

    def compute(self, startup=False):
        self.transient_group()
        self.expect("Begin encoding compute pass with '' label")
        self.bind(0, "")
        self.expect("ComputePass::dispatch [1, 1, 1]")
        self.expect("Finished encoding compute pass (success)")
        self.submit(0 if startup else 1)

    def render(self, callbacks, chart=None):
        self.expect(FINISH)
        if chart:
            self.expect("BindGroup::drop " + chart)
        self.expect("render begin " + self.owner)
        index = self.submit(callbacks)
        token = "SubmissionIndex { index: " + index + " }"
        self.expect("render submit=" + token)
        return token

    def startup(self):
        self.device()
        self.expect("compute begin " + self.owner)
        self.compute(startup=True)
        src = self.diagnostic(4)
        self.idle()
        self.expect("compute complete 11^2=121 readback=4 " + self.owner)
        require(self.take(buffer_record("viewport input binding=0", 4)) == (src,), "wrong chart input")
        self.create((3, 5))
        chart = self.group()
        self.expect("viewport write fragment=chart native=" + self.images[0][2])
        self.expect("Begin encoding render pass with 'preview' label")
        self.expect("RenderPass::set_pipeline RenderPipeline with 'preview' label")
        self.bind(0, "compute result")
        self.expect("RenderPass::draw 3 1 0 0")
        self.render(0, chart)
        self.waited(self.last)
        self.expect("render complete " + self.owner)
        self.register(0)
        self.expect("egui register image=User(0)")

    def split_upload(self, points):
        # One loader and one painter share a queue. They can even enter submit
        # concurrently. Partition ONLY this load interval into two ordered chains.
        start = self.pos
        end = next((i for i in range(start, len(self.lines))
                    if self.lines[i].startswith(("viewport create", "viewport encode"))), None)
        require(end is not None, "missing load boundary")
        block = self.lines[start:end]
        fields = [i for i, line in enumerate(block) if line.startswith("model field")]
        require(len(fields) == 3, "missing upload fields")
        buffers = []
        for j, (i, width) in enumerate(zip(fields, (40, 12, 4), strict=True)):
            match = re.fullmatch(buffer_record(f"model field={j}", points * width), block[i])
            require(match, "wrong model field")
            buffers.append(match[1])
        if points == 5:
            self.amber = buffers
        finish = block.index(FINISH)
        complete = next((i for i, line in enumerate(block) if line.startswith("ui complete")), -1)
        calls = [i for i, line in enumerate(block) if line.startswith((SUBMIT, CALLBACK, WAIT, MAINTAIN))]
        require(len(calls) == 12, "missing or extra upload/UI submission")
        starts = [i for i in calls if block[i] == SUBMIT]
        returns = [i for i in calls if block[i].startswith(RETURN)]
        require(len(starts) == len(returns) == 2, "unpaired upload/UI submission")

        def chain(result):
            index = block[result][len(RETURN):]
            return [SUBMIT, RETURN + index, CALLBACK + " " + self.queue, CALLBACK,
                    wait(index), MAINTAIN + index]

        for s, r in product(starts, returns):
            # Try both assignments of the identical callback records.
            callbacks = [[i for i in calls if block[i] == event] for event in chain(r)[2:]]
            for tail in product(*callbacks):
                loader = [s, r, *tail]
                if fields[-1] < s and loader == sorted(loader):
                    ui = [i for i in calls if i not in loader]
                    if (finish < ui[0] and ui[-1] < complete and ui[1] in returns
                            and [block[i] for i in ui] == chain(ui[1])):
                        remove = set(fields + loader)
                        self.lines[start:end] = [line for i, line in enumerate(block) if i not in remove]
                        return  # screen() consumes and verifies the remaining chain.
        raise ValueError("unmatched loader/UI queue events")

    def indexed(self, count=None):
        self.expect("RenderPass::set_index_buffer Buffer with 'egui_index_buffer' label")
        self.expect("RenderPass::set_vertex_buffer 0 Buffer with 'egui_vertex_buffer' label")
        indices, = self.take(r"RenderPass::draw_indexed ([1-9][0-9]*) 1 0 0 0")
        require(int(indices) % 3 == 0 and (count is None or int(indices) == count), "wrong indexed draw")

    def screen(self, image, *, initial=False, pending=None, release=None):
        tex, view, native = self.texture((1040, 576), SCREEN, "independent UI")
        self.expect("screen view=" + native)
        if initial:
            self.font, font_view, _ = self.texture(
                (2048, 32), "COPY_DST | TEXTURE_BINDING", "egui_texid_Managed(0)")
            self.font_group = self.group()
            self.expect("TextureView::drop " + font_view)
            self.expect("eframe painter bound " + self.owner)
        if image is not None:
            require(image in self.groups, "unregistered UI image")
            self.expect("egui prepare native " + self.owner)
            self.expect(f"ui paint image=User({image}) " + self.owner)
        self.expect("Begin encoding render pass with '' label")
        self.expect("RenderPass::set_pipeline RenderPipeline with 'egui_pipeline' label")
        self.bind(0, "egui_uniform_bind_group")
        if not initial:
            self.bind(1, "egui_texid_Managed(0)")
            # Chart, empty viewport and model have different managed meshes.
            for _ in range(1 if image == 0 else 7 if image is None else 8):
                self.indexed()
        if image is not None:
            # All set_bind_group events are retained. No intervening rebind,
            # even to the font, is allowed before the indexed draw.
            self.bind(1, f"egui_user_image_{image}")
            self.indexed(30 if image == 0 else 6)
        self.expect(FINISH)
        if pending:
            # The earlier render callback may run inside submit or during poll.
            done = self.lines.index("render complete " + self.owner, self.pos)
            require(self.peek() == SUBMIT and done > self.pos and
                    self.lines[done+1:done+2] == ["viewport notify generation=1 event=" + pending],
                    "missing render completion")
            del self.lines[done:done+2]
        self.waited(self.submit(int(image is not None)))
        if pending:
            require(done <= self.pos, "late render completion")
        if image is not None:
            self.expect(f"ui complete image=User({image}) " + self.owner)
        if release:
            self.expect("viewport notify generation=1 event=" + release)
        self.expect("TextureView::drop " + view)
        if self.previous:
            self.expect("Texture::drop " + self.previous)
        self.previous = tex

    def produce(self, asset, frame, zoom):
        slot = (frame - 1) % 2
        image = slot + 1
        tag = f"generation=1 slot={slot} frame={frame}"
        native = self.images[image][2]
        self.expect(f"viewport encode {tag} view=" + native)
        if asset:
            self.compute()
            self.take(buffer_record("viewport input binding=0", 36 * (6-asset)))
        self.expect("model attachment visible=" + ("true" if asset else "false") + " native=" + native)
        if asset:
            self.transient_group()
        self.expect("Begin encoding render pass with 'PLY viewport' label")
        if asset:
            self.expect("RenderPass::set_pipeline RenderPipeline with 'PLY footprints' label")
            self.bind(0, "PLY projection")
            self.expect(f"RenderPass::draw 6 {6-asset} 0 0")
        token = self.render(3 if asset else 1)
        self.expect(f"viewport submitted {tag} index={token}")
        render = f"Render({slot}, {frame})"
        release = f"Release({1-slot}, {frame-1})"

        def collect(event, state, other, newest):
            pair = [state, other] if slot == 0 else [other, state]
            self.expect(f"viewport collect generation=1 event={event} slots=Slots {{ "
                        f"state: [{', '.join(pair)}], newest: {newest} }}")

        if frame > 1 and not zoom:
            self.expect("viewport notify generation=1 event=" + release)
        self.screen(2-slot if zoom else None, pending=render, release=release if zoom else None)
        ready = f"Ready({frame})"
        if zoom:
            collect(render, ready, f"Reading({frame-1})", frame)
            collect(release, ready, "Free", frame)
        else:
            if frame > 1:
                collect(release, f"Writing({frame})", "Free", frame-1)
            collect(render, ready, "Free", frame)
        self.expect("viewport read " + tag)
        if image not in self.groups:
            self.register(image)
        return image

    def readback(self):
        dest, = self.take(rf'Device::create_buffer\("diagnostic UI only"\) -> ({BUFFER})')
        self.fresh(dest)
        self.expect(f"CommandEncoder::copy_texture_to_buffer {self.previous} -> {dest} (1040, 576, 1)")
        index = self.submit()
        mapped = self.mapping(dest, 2506752)
        self.waited(index)
        self.expect(mapped)
        self.expect("Texture::drop " + self.previous)
        self.previous = None

    def finish(self, frame):
        self.idle()
        for image, group in self.groups.items():
            self.expect("BindGroup::drop " + group)
            self.expect(f"Destroy raw BindGroup with 'egui_user_image_{image}' label")
            if image == 0:
                self.expect("egui unregister image=User(0) completed=88 size=(3, 5, 1)")
                self.expect(f"viewport notify generation=1 event=Release({(frame-1)%2}, {frame})")
            else:
                self.expect(f"viewport unregister image=User({image})")
        self.expect("BindGroup::drop " + self.uniform)
        self.expect("Texture::drop " + self.font)
        self.expect("BindGroup::drop " + self.font_group)
        for i in (1, 2, 0):
            tex, view, native = self.images[i]
            target = native.split("texture: ", 1)[1].removesuffix(" }")
            self.expect("viewport retire target=" + target)
            self.expect("TextureView::drop " + view)
            self.expect("Texture::destroy " + tex)
            self.expect("Texture::drop " + tex)
        require(self.pos == len(self.lines), "extra Metal events")

    def verify(self, nonce, steps, models, errors):
        self.startup()
        image = 0
        for row, _, changed in steps:
            action, step = row[:2]
            asset, frame, _, _, completed = row[9:]
            self.expect(f"scene begin {nonce} {step} {action}")
            if step == 0:
                self.screen(None, initial=True)
            if action in models:
                self.split_upload(6-asset)
                self.screen(image)
            if step == 0:
                for _ in range(2):
                    self.create((600, 480))
                for slot in range(2):
                    self.expect(f"viewport pair generation=1 slot={slot} view=" + self.images[slot+1][2])
            if changed:
                image = self.produce(asset, frame, action == "zoom")
            for _ in range(3 - int(changed) - int(action in models)):
                self.screen(image)
            self.readback()
            if action in errors:
                for size, buffer in zip((200, 60, 20), self.amber, strict=True):
                    self.diagnostic(size, buffer)
                self.waited(self.submit(1))
            self.expect(f"scene end {nonce} {step} {frame} {completed}")
        self.finish(frame)
