#!/usr/bin/env python3
"""Check a local #97 LLDB log. No binary, payload or GPU access here."""
from collections import Counter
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


def checked_run(log, names, prefix):
    """Require one concrete location per symbol and all its hits, even zero."""
    before, run = log.split("(lldb) run\n")
    run, summary = run.split("(lldb) breakpoint list\n")
    require("exited with status = 0" in run and "Traceback" not in log and "error:" not in log,
            "incomplete probe")
    locations = re.findall(r"^Breakpoint (\d+): where = .*::(\w+) at .*address = ", before, re.M)
    require(locations == [(str(i), name) for i, name in enumerate(names, 1)], "missing or ambiguous breakpoint")
    hits = Counter(re.findall(r"^" + prefix + r"(\w+)", run, re.M))
    require(set(hits) <= set(names.values()), "unexpected hit")
    totals = re.findall(r"^  (\d+)\.1: where = .*::(\w+) at .*hit count = (\d+)", summary, re.M)
    require([(i, symbol) for i, symbol, _ in totals] == locations, "missing hit counts")
    for i, symbol, n in totals:
        require(hits[names[symbol]] == int(n), f"lost hits for {symbol}")
        header, = re.findall(rf"^{i}: regex = '{symbol}\$', locations = 1(.*)$", summary, re.M)
        require(header == f", resolved = 1, hit count = {n}"
                or (symbol == "device_create_bind_group" and header.strip() == "Options: disabled"),
                f"inconsistent LLDB summary for {symbol}")
    return run


def check(log):
    names = {key: key for key in ("transfer_phase", "queue_write_buffer",
             "queue_validate_write_buffer", "queue_write_staging_buffer",
             "command_encoder_copy_buffer_to_buffer")}
    names["device_create_buffer"] = "create"
    log = checked_run(log, names, "probe_")
    require("native_training ... ok" in log, "incomplete training")
    phases = re.findall(r'^probe_transfer_phase (\d+)\ntransfer_phase=(\d+)$', log, re.M)
    require(phases == [(str(i), str(i)) for i in range(1, 13)], "phase mismatch")
    blocks = re.split(r'^probe_transfer_phase \d+\n', log, flags=re.M)
    require(len(blocks) == 13 and "probe_" not in blocks[-1], "unexpected phase")
    require(log.count("viewport complete binding=") == 6 and
            re.findall(r"^frame=(\d+) dispatches=", log, re.M) == list("123456"),
            "expected six ordered frame completions")
    last_submit = 0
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
            completions = re.findall(r"^viewport complete binding=.*\nframe=(\d+) dispatches=(\d+) "
                                    r"submit=(\d+) device_requests=1$", block, re.M)
            require(len(completions) == 1, f"frame {phase} missing completion")
            frame, dispatches, submit = map(int, completions[0])
            indices = re.findall(r"^wgpu_event=Queue::submit returned submit index (\d+)$", block, re.M)
            end = block.index("viewport complete binding=")
            require(frame == phase and dispatches > 0 and submit > last_submit
                    and block.count("viewport complete binding=") == 1
                    and indices and int(indices[-1]) == submit
                    and block.index(label) < block.rindex("wgpu_event=Queue::submit returned") < end,
                    f"frame {phase} incomplete or out of order")
            last_submit = submit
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
