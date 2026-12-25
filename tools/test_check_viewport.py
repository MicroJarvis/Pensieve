"""Black-box mutations of a real #114 capture. Never modify the input logs."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from check_deps import require
from check_texture_transfers import raw
from check_viewport import hits, submissions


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


def main(source):
    output = Path(tempfile.mkdtemp(prefix="mutations-", dir=source))
    print(output, flush=True)
    checker = Path(__file__).with_name("check_viewport.py")
    log = (source / "capture.log").read_text()
    cases = [*regressions(log), *additional(log)]
    # A bad final control must suppress success for all cases, even capture.
    last = (source / "reupload.log").read_text()
    cases.append(("late-failure", replace(last, "step end 5", "deleted"), ["incomplete sequence"]))
    for name, changed, reasons in cases:
        dest = output / name
        result = run_case(source, dest, checker, changed, "reupload" if name == "late-failure" else "capture")
        if reasons:
            require(result.returncode == 1 and not result.stdout and not list(dest.glob("*.jsonl")) and
                    all(reason in result.stderr.decode() for reason in reasons), f"wrong rejection for {name}")
        else:
            require(result.returncode == 0 and not result.stderr and
                    b"PASS capture samples=6 relay_bytes=0 reupload_bytes=[0, 0, 0, 0, 0, 0]" in result.stdout,
                    f"false positive for {name}")
    print(f"PASS {len(cases)} viewport mutations")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
