#!/usr/bin/env python3
"""Check a local #97 LLDB log. No binary, payload or GPU access here."""
import json
from pathlib import Path
import re
import sys

from check_deps import require


# Match wgpu_core::id::RawId::zip on the pinned arm64 debug build.
def destination(raw, offset, size):
    require(size > 0 and offset % 4 == size % 4 == 0, "invalid transfer extent")
    return raw & 0xffffffff, raw >> 32, offset, size


def overlap(write, model):
    _, _, start, size = write
    return sum(max(0, min(start + size, base + length) - max(start, base))
               for index, epoch, base, length in model if write[:2] == (index, epoch))


def events(block):
    created = [tuple(map(int, m)) for m in re.findall(
        r'^wgpu_event=Device::create_buffer.* -> BufferId\((\d+),(\d+)\)$', block, re.M)]
    copies, direct, staged = [], [], []
    pending = None
    for line in re.findall(r'^probe_.*$', block, re.M):
        kind, *args = line.split()
        values = list(map(int, args))
        if kind == "probe_queue_write_buffer":
            direct.append(destination(*values))
        elif kind == "probe_queue_validate_write_buffer":
            require(pending is None, "ambiguous staging write")
            pending = values
        elif kind == "probe_queue_write_staging_buffer":
            require(pending and values == pending[:2], "unmatched staging write")
            staged.append(destination(*pending))
            pending = None
        elif kind == "probe_command_encoder_copy_buffer_to_buffer":
            raw, offset, some, size = values
            require(some == 1, "copy size unknown")
            copies.append(destination(raw, offset, size))
        else:
            require(line == "probe_create", f"unexpected event {line}")
    require(pending is None, "missing staging commit")
    # Independently compare LLDB hits to successful creates and API logs.
    require(len(created) == block.count("probe_create\n") == block.count("wgpu_event=Device::create_buffer"),
            "create count differs")
    require(len(direct) == block.count("wgpu_event=Queue::write_buffer"), "write count differs")
    logged = [tuple(map(int, m)) for m in re.findall(
        r'^wgpu_event=CommandEncoder::copy_buffer_to_buffer .* -> BufferId\((\d+),(\d+)\) Some\((\d+)\)bytes$',
        block, re.M)]
    require(len(logged) == block.count("wgpu_event=CommandEncoder::copy_buffer_to_buffer")
            and logged == [(i, e, n) for i, e, _, n in copies], "copy destinations differ")
    return created, direct, staged, copies


def check(log):
    require("native_training ... ok" in log and "exited with status = 0" in log
            and "Traceback" not in log and "error:" not in log, "incomplete probe")
    require(len(re.findall(r'^Breakpoint \d+: where = .* at .*address = ', log, re.M)) == 6,
            "expected six unique breakpoint locations")
    phases = re.findall(r'^probe_transfer_phase (\d+)\ntransfer_phase=(\d+)$', log, re.M)
    require(phases == [(str(i), str(i)) for i in range(1, 13)], "phase mismatch")
    blocks = re.split(r'^probe_transfer_phase \d+\n', log, flags=re.M)
    require(len(blocks) == 13 and "probe_" not in blocks[-1], "unexpected phase")
    # The LLDB command echo also contains the event names. Discard it.
    blocks[0] = blocks[0].split("(lldb) run\n")[1]
    model, seen = [], set()
    for phase, block in enumerate(blocks[:-1]):
        if phase <= 6:
            label = f"frame={phase} model=" if phase else "after_step model_slices="
            line, = [s for s in block.splitlines() if s.startswith(label)]
            slices = [tuple(map(int, m)) for m in re.findall(
                r'BufferId\((\d+),(\d+)\).*?\}, (\d+), (\d+), \d+\)', line)]
            if phase == 0:
                model = slices
                require([s[3] for s in model] == [160, 48, 16], "missing model ranges")
            require(slices == model, "model destinations changed")
        creates, direct, staged, copies = events(block)
        backing = {s[:2] for s in model}
        new = [b for b in creates if b in backing]
        if phase == 0:
            require(set(new) == backing and len(new) == len(backing), "backing creates missing")
        for buf in creates:
            require(buf not in seen, "duplicate buffer generation")
            seen.add(buf)
        writes = direct + staged
        require(all(w[:2] in seen for w in writes + copies), "unknown destination")
        uploads = [n for w in writes if (n := overlap(w, model))]
        copied = [n for w in copies if (n := overlap(w, model))]
        if phase > 6:
            require(len(creates) == int(phase == 9) and not new, "unexpected control allocation")
            require(copies == (model if phase == 10 else []), "unexpected control copies")
        if 1 <= phase <= 6:
            require(not (uploads or new or copied), f"frame {phase} touched model storage")
        elif phase == 7:
            require(direct == model and not staged, "in-place writes missed")
        elif phase == 8:
            require(staged == model and not direct, "staged writes missed")
        elif phase == 9:
            require(writes == [(*creates[0], 0, 224)] and not uploads, "temporary control failed")
        elif phase == 10:
            require(copied == [160, 48, 16] and not writes, "GPU copies missed")
        elif phase == 11:
            i, epoch, offset, _ = model[0]
            require(direct == [(i, epoch, offset + 4, 4)] and not staged and uploads == [4],
                    "partial write missed")
        yield dict(phase=phase, model_uploads=len(uploads), model_upload_bytes=sum(uploads),
                   model_creates=len(new), model_copies=len(copied), model_copy_bytes=sum(copied),
                   other_uploads=len(writes) - len(uploads), other_creates=len(creates) - len(new),
                   other_copies=len(copies) - len(copied), model=model)


if __name__ == "__main__":
    rows = list(check(Path(sys.argv[1]).read_text()))
    for row in rows:
        print(json.dumps(row))
