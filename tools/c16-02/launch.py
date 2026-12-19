"""Serial invocations of P via subprocess. No read end or T ownership here."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import sys
import struct

import budget
import semantics

RESERVATIONS = ('proof_record', 'container_headers', 'startup_fields', 'binding', 'evidence_parse', 'proof_decode', 'proof_values', 'proof_rows', 'stream_decode', 'phase_scratch', 'file_handles', 'launch_tables', 'evidence_sources', 'queue_scratch', 'proof_input')
TEST = "gpu_raster_vjp::option1_verify::window"
FAULTS = ("normal", "eof", "stop", "bad", "late", "last", "out", "err", "both",
          "congest", "short", "limit", "full", "intr", "early", "leak", "tail-first",
          "status-first", "natural", "dup", "exec")
MODES = ("control", "layout")
SUCCESS = {"normal", "short", "intr", "tail-first", "status-first"}
EARLY = {"early": 73, "dup": 75, "exec": 76}


def digest(path):
    with path.open("rb", buffering=0) as file:
        block = bytearray(262143)
        budget.check_object("launcher_digest", 1, 1, block.__alloc__())
        require(block.__alloc__() == len(block) + 1, "bytearray storage")
        result = hashlib.sha256()
        while size := file.readinto(block):
            result.update(memoryview(block)[:size])
        return result.hexdigest()


def write(path, payload):
    with path.open("x", buffering=8192) as file:
        json.dump(payload, file, sort_keys=True, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def require(condition, field):
    if not condition:
        raise ValueError(field)


def rows(path):
    raw = budget.bounded(path, 3584).decode("ascii").splitlines()
    require(len(raw) <= 14 and all(0 < len(line) < 256 for line in raw), "parent log capacity")
    return [dict(re.findall(r"(\w+)=(\S+)", line)) for line in raw]


def complete(status, pid, lines, fault, mode, generation):
    # Receipt is external. A line written before a signal is not a terminal status.
    if status != int(fault not in SUCCESS) or len(lines) < 5:
        return False
    first, terminal, out, err, last = lines[0], *lines[-4:]
    return (first.get("parent") == str(pid) and first.get("run") == str(generation)
            and first.get("fault") == fault and first.get("mode") == mode
            and int(first.get("child", 0)) > 0 and int(terminal.get("wait4", 0)) > 0
            and int(terminal.get("raw", -1)) == EARLY.get(fault, 0) << 8
            and int(first.get("control", 8193)) <= 8192 and int(first.get("blocks", 0)) == 32768
            and int(first.get("disk", 0)) >= budget.DISK
            and 0 < int(first.get("begin", 0)) < int(last.get("pre_exit", 0))
            and all(int(first["begin"]) <= int(value) <= int(last["pre_exit"])
                    for value in (terminal.get("wait4", 0),out.get("eof", 0),err.get("eof", 0)))
            and int(terminal.get("exit", -1)) == EARLY.get(fault, 0)
            and int(terminal.get("signal", -1)) == 0 and int(terminal.get("rss", 0)) > 0
            and out.get("stream") == "0" and err.get("stream") == "1"
            and all(int(item.get("eof", 0)) > 0 for item in (out, err))
            and int(last.get("self_rss", 0)) > 0 and last.get("ack_closes") == "1"
            and last.get("first") is not None and (last["first"] == "0") == (fault in SUCCESS))


def verify(directory, status, pid, fault, mode, generation):
    budget.check_object("launcher_log", 1, 1, (directory / "parent.log").stat().st_size)
    lines = rows(directory / "parent.log")
    require(len(lines) <= 14 and all(len(line) <= 12 for line in lines), "parent rows")
    budget.check_object("parent", 1, 1, int(lines[0]["control"]))
    budget.check_object("blocks", 1, 1, int(lines[0]["blocks"]) // 2)
    budget.check_object("exception", int(lines[0]["exception"]), int(lines[0]["alignment"]), 1)
    require(complete(status, pid, lines, fault, mode, generation), "incomplete terminal")
    require(int(lines[0]["exception"]) == 64 and int(lines[0]["alignment"]) == 16, "C ABI")
    terminal, out, err, last = lines[-4:]
    for item, name in ((out, "owner.out"), (err, "owner.err")):
        size = (directory / name).stat().st_size
        require(size == int(item["saved"]) <= 16777216, name)
        ceiling = 16777216 + (32768 if name == "owner.err" else 0)
        require(size <= int(item["seen"]) <= ceiling, "stream count")
        if int(item["seen"]) != size:
            require(fault in ("limit", "full") and int(item["first_lost"]) == size, "gap")
    require(all(int(point["point"]) == index for index,point in
                enumerate((line for line in lines if "point" in line), 1)), "checkpoint order")
    if fault in ("exec", "dup"):
        require(int(terminal["stage"]) == EARLY[fault] and int(terminal["errno"]), "exec failure")
        require(not (directory/"owner.state").exists(), "unexpected handshake")
        return
    require(terminal["stage"] == terminal["errno"] == "0", "startup failure")
    journal = budget.bounded(directory / "owner.state", 16384).decode("ascii")
    require(journal.startswith(f"start run={generation} mode={mode} fault={fault} pid={lines[0]['child']} "), "handshake")
    if fault == "early":
        require(journal.endswith("early no_owner=1\n"), "early child")
        return
    require("unwind payload=static_str drop=1 empty=1 original_tail=0" in journal, "unwind")
    require(journal.count("retire=") == 3 and "end checkpoints=8 " in journal, "owner tail")
    require(re.findall(r"retire=(\w+)",journal) == ["Ready","LateError","Expired"], "owner order")
    require('command=Some("submit") returned=Some("wait") cleanup=Some("wait")' in journal, "latched cause")
    require(journal.count("peak=48") == 3 and journal.count("old_rejected=1") == 1, "resource peak")
    require("retained=0 dropped=1 fresh=" in journal, "owner ledger")
    require((int(journal.split("fresh=")[-1]) > 0) == (mode == "layout"), "revocation")
    if fault in SUCCESS:
        require("end checkpoints=8 transport=None " in journal and last["stops"] == "8", "clean run")
    if fault in ("eof", "stop", "bad", "late", "last", "out", "err", "both", "congest", "natural"):
        require("end checkpoints=8 transport=Some" in journal, "missing T detection")
    if fault in ("out", "err", "both"):
        require("BrokenPipe" in journal, "missing EPIPE")
        streams = re.findall(r"fixture_stream=(\d) offered=(\d+) written=(\d+) first_gap=(\S+)", journal)
        require(len(streams) == 2, "fixture counters")
        for index, offered, written, gap in streams:
            cut = fault == "both" or fault == ("out", "err")[int(index)]
            require((int(offered) > int(written)) == cut and (gap != "None") == cut, "fixture gap")
    if fault in ("eof", "stop", "bad", "late"):
        require(last["stops"] == "1", "ACK cut")
    if fault == "last":
        require(last["stops"] == "8", "last ACK")
    if fault == "natural":
        require("nested=true" in journal, "held natural failure")
    if fault in ("intr", "short"):
        require(int(last[fault]) > 0, fault)
    if fault in ("limit", "full"):
        require(any(int(item["seen"]) > int(item["saved"]) for item in (out,err)), "discard")
    if fault in ("tail-first", "status-first"):
        require((max(int(out["eof"]),int(err["eof"])) < int(terminal["wait4"])) == (fault=="tail-first"), "tail order")
    if fault == "leak":
        require(int(err["eof"]) > int(terminal["wait4"]), "retained writer")


    from replay import snapshots
    semantics.proof(directory, mode, fault, journal, lines, snapshots)


def case_shape(cases):
    slots = (cases.__sizeof__() - [].__sizeof__()) // 8
    budget.check_object('case_list', 8, 8, slots)
    budget.check_object('case_header', 1, 1, sys.getsizeof([]))
    for case in cases:
        budget.check_object('launcher_cases', 1, 1, sys.getsizeof(case))
    return slots


def csv_width(root):
    return max(len(field) for name in ('capacity.csv','physical.csv','edges.csv')
               for line in budget.bounded(root/name, 16384).splitlines() for field in line.split(b','))


def account(root, directory, measured, arguments, cases):
    # The object table charges every allowed branch simultaneously. Here
    # each observation is a payload capacity, a file extent, or a count of
    # occupied slots in its named reservation. Never infer storage from RSS.
    lines = rows(directory / "parent.log")
    first, out, err, last = lines[0], *lines[-3:]
    control_align, block, scratch, integer, int_align, ptr, ptr_align, char, char_align = (
        int(value) for value in first["abi"].split("/"))
    require((integer, int_align, ptr, ptr_align, char, char_align) == (4, 4, 8, 8, 1, 1), "ABI")
    require(int(first["control"]) % control_align == 0 and control_align == 8, "P alignment")
    require(2 * block == int(first["blocks"]) and scratch == 256, "stream storage")
    journal = directory / "owner.state"
    extent = journal.stat().st_size if journal.exists() else 0
    pending = root / "pending"
    log_size = (directory / "parent.log").stat().st_size
    abi = budget.bounded(root / "abi.txt", 16384)
    # The launcher limits names before creating a directory or starting P.
    longest = max(len(os.fsencode(path)) + 1 for path in directory.iterdir())
    fields = sum(len(row) for row in lines)
    require(max(map(len, lines)) <= 12 and fields <= 112, "field slots")
    require(max(sys.getsizeof(item) for row in lines for item in row.items()) <= 256, "field tuple")
    require(max(sys.getsizeof(key) + sys.getsizeof(value)
                for row in lines for key, value in row.items()) <= 256, "field payload")
    require(len(budget.OBJECTS) <= budget.OBJECTS["alignment"][2], "alignment copies")
    require(sys.getsizeof(budget.OBJECTS) <= 176 * 256, "schema dictionary")
    require(sys.getsizeof(measured) <= 176 * 256, "measurement dictionary")
    require(all(sys.getsizeof(key) + sys.getsizeof(value) <= 256
                for key, value in budget.OBJECTS.items()), "schema tuple")
    measured.update({
        "exception": (int(first["exception"]), int(first["alignment"]), 1),
        "launch_env": (ptr, ptr_align, 7 + 4),
        "startup": (integer, int_align, 2),
        "csv_buffer": (struct.calcsize("I"), int_align, 32768),
        "alignment": (16, 16, 1),
    })
    # Byte slices have stride one. The aligned C aggregates and stack
    # frames use complete sizeof and compiler .su extents respectively.
    sizes = {
        "parent": int(first["control"]), "blocks": block, "scratch": scratch,
        "arguments": arguments, "control_args": arguments, "launcher_args": arguments,
        "launcher_digest": 262144, "launcher_paths": longest, "launcher_log": log_size,
        "launcher_state": extent, "launcher_io": 8192,
        "launcher_records": max(len(line) for line in budget.bounded(directory / "parent.log", 3584).splitlines()),
        "launcher_cases": max(map(sys.getsizeof, cases)),
        "csv_fields": csv_width(root),
        "files": max((root / name).stat().st_size for name in
                     ("capacity.csv", "edges.csv", "physical.csv", "images.json")),
        "parent_log": max(len(line) + 1 for line in budget.bounded(directory / "parent.log", 3584).splitlines()),
        "receipt": (directory / "receipt.json").stat().st_size, "pending": pending.stat().st_size,
        "journal": 16384 if journal.exists() else 0, "stdout_queue": int(out["seen"]),
        "stderr_queue": min(int(err["seen"]), 16777216),
        "overflow_tail": max(int(err["seen"]) - 16777216, 0),
        "ack_queue": int(last["stops"]), "stdio": 8192,
        "schema_bytes": budget.CONTRACT.stat().st_size,
        "schema_objects": max(sys.getsizeof(k) + sys.getsizeof(v) for k, v in budget.OBJECTS.items()),
        "abi_input": len(abi), "abi_rows": max(map(sys.getsizeof, abi.splitlines())),
        "stack_input": (root / "parent.su").stat().st_size,
        "abi_tables": max(map(sys.getsizeof, measured)), "status_copy": extent,
        "launcher_table": max(sys.getsizeof(row) // len(row) for row in lines),
        "executable_paths": max(len(os.fsencode(root / f)) + 1 for f in ("parent", "leaf")),
        "file_pages": os.sysconf("SC_PAGESIZE"),
        "object_table": max(sys.getsizeof(k) + sys.getsizeof(v) for k, v in measured.items()),
    }
    measured['case_list'] = (8, 8, case_shape(cases))
    sizes['case_header'] = sys.getsizeof([])
    sizes['proof_file'] = 131072 if (directory/'owner.proof').exists() else 0
    sizes['checkpoint_log'] = (directory/'first.error').stat().st_size if (directory/'first.error').exists() else 0
    # Parser scratch and simultaneous copies are reservations. They are
    # accounted at their full declared capacity even for early exit.
    for key in RESERVATIONS:
        width, slots, _ = budget.OBJECTS[key]
        measured[key] = (width, width, slots)
    for key, count in sizes.items():
        measured[key] = (1, 1, count)
    require(len(measured) + 1 <= 176, "measurement rows")
    require(set(measured) == budget.OBJECTS.keys() - {"object_log"}, "object coverage")
    with (directory / "objects.tsv").open("xb") as output:
        for key, item in measured.items():
            budget.check_object(key, *item)
            line = ("%s\t%d\t%d\t%d\n" % (key, *item)).encode("ascii")
            budget.check_object("object_log", 1, 1, output.tell() + len(line))
            output.write(line)
        output.flush()
        os.fsync(output.fileno())


def close_run(root, directory, status, pid, fault, mode, generation):
    from replay import check_objects
    pending = root / 'pending'
    require(pending.is_file(), 'missing pending')
    try:
        verify(directory, status, pid, fault, mode, generation)
        check_objects(root, directory, budget.OBJECTS, None)
        receipt = json.loads(budget.bounded(directory/'receipt.json',4096))
        require((receipt['pid'],receipt['status'],receipt['name'],receipt['mode'],receipt['generation']) ==
                (pid,status,fault,mode,generation), 'receipt mismatch')
        inspect_seal(root, directory, pending, receipt)
    except Exception as error:
        write(directory/'refusal.json', {'error': str(error)[:256], 'generation':generation})
        raise
    pending.rename(directory/('accepted' if fault in SUCCESS else 'rejected-closed'))


def inspect_seal(root, directory, seal, receipt):
    pre = json.loads(budget.bounded(seal,8192))
    require(pre['files'] == json.loads(budget.bounded(root/'images.json',16384)), 'image binding')
    require(pre['binding'] == digest(root/'binding.json'), 'build binding')
    require(pre['generation'] == receipt['generation'] and pre['start_ns'] < receipt['end_ns'], 'run identity')
    require(Path(pre['cwd']).name == directory.name and pre['disk'] >= budget.DISK, 'preflight')
    args = [bytes.fromhex(pre[key]).decode('ascii').split('\0') for key in ('P','T','env')]
    control, leaf, env = args
    mode, fault, gen = receipt['mode'], receipt['name'], str(receipt['generation'])
    require(control[2:] == [mode,fault,gen,''] and set(control[:2]) == set(pre['files']), 'P argv')
    require(leaf == [control[1],'--ignored','--exact',TEST,'--test-threads=1','--nocapture',''], 'T argv')
    require(env == ['C16_MODE='+mode,'C16_FAULT='+fault,'C16_RUN='+gen,''], 'environment')


def issue(root, files, generation, mode, fault, cases=()):
    pending = root / "pending"
    require(not pending.exists(), "frozen")
    free, measured = budget.preflight(root)
    require(len(files) == 2 and cases and len(cases) <= 42, "launch set")
    for path, signature in files.items():
        require(digest(Path(path)) == signature, path)
    directory = root / f"{generation:03}-{fault}-{mode}"
    budget.check_object("launcher_paths", 1, 1, len(os.fsencode(directory)) + 1)
    require(len(os.fsencode(directory / "rejected-closed")) < 256, "path limit")
    case_shape(cases)
    budget.check_object('csv_fields',1,1,csv_width(root))
    require(len(sys.argv) <= 44 and all(len(os.fsencode(arg)) <= 255 for arg in sys.argv), 'launcher arguments')
    directory.mkdir()
    args = [*files, mode, fault, str(generation)]
    command = [args[1], "--ignored", "--exact", TEST, "--test-threads=1", "--nocapture"]
    env = [f"C16_MODE={mode}", f"C16_FAULT={fault}", f"C16_RUN={generation}"]
    def encoded(items):
        return b"".join(os.fsencode(word)+b"\0" for word in items)
    argument_bytes = sum(len(encoded(items)) + 8 * (len(items) + 1) for items in (args, command, env))
    require(argument_bytes < 4096, "argv")
    write(pending, {"binding": digest(root/"binding.json"), "generation": generation, "cwd": str(directory), "disk": free,
                    "files": files, "P": encoded(args).hex(), "T": encoded(command).hex(),
                    "env": encoded(env).hex(), "start_ns": time.monotonic_ns()})
    budget.check_object("pending", 1, 1, pending.stat().st_size)
    with (directory/"parent.log").open("xb") as log:
        with subprocess.Popen(args, cwd=directory, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, close_fds=True, env={}) as parent:
            try:
                status = parent.wait(timeout=36)
            except subprocess.TimeoutExpired:
                write(directory/'unresolved.json', {'pid':parent.pid, 'generation':generation,
                      'prefix': (directory/'parent.log').stat().st_size, 'frozen':True})
                status = parent.wait()
                raise ValueError('parent deadline exceeded')
        log.flush()
        os.fsync(log.fileno())
    write(directory/"receipt.json", {"pid": parent.pid, "status": status,
          "end_ns": time.monotonic_ns(), "name": fault, "mode": mode, "generation": generation})
    budget.check_object("receipt", 1, 1, (directory/"receipt.json").stat().st_size)
    account(root, directory, measured, argument_bytes, cases)
    close_run(root, directory, status, parent.pid, fault, mode, generation)
    print(directory.name, status, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="*")
    options = parser.parse_args()
    root = options.root.resolve(strict=True)
    budget.preflight(root)
    require(not (root/"pending").exists(), "frozen")
    require(not sys.flags.optimize and sys.implementation.name == "cpython", "interpreter")
    require(len(options.cases) <= len(FAULTS)*len(MODES), "case capacity")
    files = {}
    for name in ("parent", "leaf"):
        path = root/name
        require(path == path.resolve(strict=True) and path.as_posix().isascii() and len(str(path))<=255, name)
        files[str(path)] = digest(path)
    for item in options.cases:
        budget.check_object("launcher_cases", 1, 1, len(item.encode("ascii")))
    budget.vectors(root)
    write(root/"images.json", files)
    cases = options.cases or [f"{fault}/{mode}" for fault in FAULTS for mode in MODES]
    require(all(0 < len(case) <= 64 for case in cases), "case capacity")
    for generation, case in enumerate(cases, 1):
        fault, mode = case.split("/")
        require(fault in FAULTS and mode in MODES and generation <= 4294967295, "whitelist")
        issue(root, files, generation, mode, fault, cases)


if __name__ == "__main__":
    main()
