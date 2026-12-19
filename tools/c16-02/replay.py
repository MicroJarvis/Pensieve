"""Recompute the sealed CPU evidence directly from per-run records."""
import csv
import json
from pathlib import Path
import re
import signal
import subprocess
import sys

from launch import FAULTS, MODES, SUCCESS, complete, digest, issue, require, rows, verify, write


def boundaries(root):
    cap = 2**32
    # Independent wide arithmetic. Each underlying store is counted once.
    totals = {}
    limits = {}
    with Path(__file__).with_name("objects.tsv").open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            group = row["group"]
            factors = [int(row[key]) for key in ("stride", "capacity", "copies")]
            require(min(factors) >= 0 and row["name"] not in limits, row)
            limits[row["name"]] = factors
            totals[group] = totals.get(group, 0) + factors[0] * factors[1] * factors[2]
    require(len(limits) == 140, "missing reservation")
    require(totals.pop("V3S") <= totals["V3"], "control slice")
    require(totals.pop("V5S") <= 262144, "stream slice")
    expected = list(totals.values())
    require(sum(expected) <= cap, "K")
    with (root / "capacity.csv").open() as source:
        table = list(csv.DictReader(source))
    require(len(table) == len(MODES) * len(expected), "capacity rows")
    for mode in MODES:
        part = [row for row in table if row["mode"] == mode]
        require([row["item"] for row in part] == list(totals), "category order")
        require([int(row["bytes"]) for row in part] == expected, "missing category")
        for index, row in enumerate(part, 1):
            require(int(row["remaining"]) == cap - sum(expected[:index]), row)
    with (root / "edges.csv").open() as source:
        edges = list(csv.reader(source))[1:]
        require(len(edges) == 34, "missing total edge")
        for other, size, unit, accepted in edges:
            other, size, unit = int(other), int(size), int(unit)
            total = other + size + (-size % unit)
            require((min(other, size) >= 0 and total <= cap) == bool(int(accepted)), total)
    with (root / "physical.csv").open() as source:
        physical = list(csv.reader(source))[1:]
        require(len(physical) == 10, "missing slot edge")
        for row in physical:
            old, new, delta, accepted = map(int, row)
            require((old+new <= 512 and delta <= 32) == bool(accepted), row)


    return limits


def check_objects(root, directory, limits, writer):
    observed = {}
    path = directory / "objects.tsv"
    for name, size, align, count in csv.reader(path.read_text().splitlines(), delimiter="\t"):
        require(name in limits and name not in observed and name != "object_log", name)
        observed[name] = int(size), int(align), int(count)
    observed["object_log"] = 1, 1, path.stat().st_size
    require(observed.keys() == limits.keys(), "missing physical record")
    abi = {}
    for line in (root / "abi.txt").read_text().splitlines():
        fields = dict(field.split("=", 1) for field in line.split())
        key = fields["object"]
        sample = tuple(int(fields[k]) for k in ("size", "align", "slots"))
        abi[key] = max(sample, abi.get(key, sample))
    require(all(observed[name] == item for name, item in abi.items()), "ABI mismatch")
    lines = rows(directory / "parent.log")
    first, out, err, last = lines[0], *lines[-3:]
    require(observed["parent"][2] == int(first["control"]), "supervisor")
    require(observed["blocks"][2] * 2 == int(first["blocks"]), "stream storage")
    require(observed["stdout_queue"][2] == int(out["seen"]), "stdout queue")
    require(int(err["seen"]) <= observed["stderr_queue"][2] + observed["overflow_tail"][2] * 4, "stderr queue")
    require(observed["exception"] == (64, 16, 1), "exception layout")
    require(0 <= int(last["stops"]) <= 8, "ACK queue")
    for key, (width, slots, copies) in limits.items():
        size, alignment, count = observed[key]
        require(0 < size <= width and 0 <= count <= slots and alignment > 0 and
                alignment & (alignment - 1) == 0 and size % alignment == 0, key)
        writer.writerow((directory.name, key, size, alignment, count, width, slots, copies,
                         size * count, width * slots * copies))


def snapshots(events):
    current = None
    for row in events:
        kind = row[3] & 65535
        if kind == 510:
            require(current is None, "nested lock row")
            current = {510: [row[4:]], "seq": row[0]}
        if 511 <= kind <= 519:
            require(current and row[4] == current["seq"], "orphan member")
            current.setdefault(kind, []).append(row[5:])
            if kind == 519:
                yield current
                current = None
    require(current is None, "missing lock tail")


def ledger(directory, group, events, writer):
    identity = None
    labels = set()
    original = {}
    freed = set()
    for snapshot in snapshots(events):
        phase, ticket, pointer, ctx, gen, lost, live, limit, idle, peak, commands, slots = snapshot[510][0]
        if identity is None:
            identity = pointer, ctx, gen
        require(identity == (pointer, ctx, gen) and pointer and gen == 1, "ledger changed")
        counts = snapshot[511][0]
        keys = (512, 515, 516, 517, 518)
        require([len(snapshot.get(k, [])) for k in keys] == counts[:5], "set counts")
        require(not any((commands, slots, idle, counts[2], counts[4])), "unexpected CPU resources")
        require(max(counts[5:10]) <= 3, "unexpected hash growth")
        submissions = {item[0]: item[2] for item in snapshot.get(512, [])}
        buffers = {item[0]: item[1:6] for item in snapshot.get(515, [])}
        staging = {item[0]: item[1:6] for item in snapshot.get(517, [])}
        members = [tuple(item[:3]) for item in snapshot.get(514, [])]
        for entry in snapshot[513]:
            require(max(entry[4:7]) <= 4, "id vector growth")
            require([sum(pair[:2] == (entry[0], kind) for pair in members)
                     for kind in range(3)] == entry[1:4], "set membership")
        require(live == sum(item[0] for item in [*buffers.values(), *staging.values()]), "bytes")
        require(peak <= 48 and limit == 48, "budget")
        if phase == 1:
            require(ticket in submissions, "pre-insert row used as acceptance")
            if ticket >= 20:
                require(len(buffers) == 1 and len(staging) == 2 and live == 48, "held shape")
                buffer = next(iter(buffers))
                require(buffers[buffer][:4] == [16, 1, 0, 2], "hold references")
                require(submissions[ticket] == int(ticket == 21), "late latch")
                require(sorted(members) == sorted([(ticket, 0, key) for key in staging] +
                                                  [(ticket, 1, buffer)] * 2), "held ids")
                original[ticket] = buffers, staging, sorted(members)
        if phase == 2 and ticket in original:
            require((buffers, staging, sorted(members)) == original[ticket], "wrong object")
        if phase == 3:
            require(ticket not in submissions, "unreaped")
            if ticket >= 20:
                held, stage, _ = original[ticket]
                require(buffers.keys() == held.keys() and all(item[3] == 0 for item in buffers.values()), "refs")
                ready = {key for key, value in stage.items() if value[1] and ticket == 20}
                require(staging.keys() == ready and all(value[2] for value in staging.values()), "map set")
                labels.add(ticket)
        if phase == 4 and not live:
            freed.update(labels)
        if phase == 4 and live == 16 and labels:
            latest = max(labels)
            require(latest in freed and not buffers.keys() & original[latest][0].keys(), "early re-lease")
            labels.remove(latest)
        if phase == 5:
            require(22 in submissions and not lost, "lost before")
        if phase == 6:
            require(lost and not (live or submissions or staging or buffers), "lost after")
            freed.add(22)
        writer.writerow([directory.name, group, snapshot["seq"], *identity, phase, ticket, lost,
                         live, peak, slots, counts[5:10], submissions, buffers, staging, members])
    if group == "owner":
        require(freed == {20, 21} and not labels, "missing reuse proof")
    if group == "lost":
        require(freed == {22}, "missing invalidation")


def pairs(directory, mode, writer, retry_writer):
    raw = (directory/"owner.out").read_text()
    require("test result: ok. 1 passed" in raw, "missing test result")
    require("tickets=8 enabled=" in raw and "tickets=9 enabled=" in raw, "ticket boundary")
    require(re.findall(r"reserve count=([0-9]+) old=([0-9]+) new=([0-9]+) overlap=([0-9]+) bytes=([0-9]+)", raw) ==
            [(str(old+1), str(old), str(new), str(old+new), str(40*(old+new)))
             for old, new in ((0,4), (4,8), (8,16), (16,32))], "migration")
    require(("tickets=9 enabled=true flags=4" in raw) == (mode == "layout"), "9th admission")
    retries = [tuple(map(int, t)) for t in re.findall(
        r"retry id=(\d+) budget=(\d+) elapsed=(\d+) sent=(\d+)", raw)]
    require([r[0] for r in retries] == [18,18,19,20,20,21,21,22,22], "ticket order")
    for ticket, budget, elapsed, sent in retries:
        require(sent == max(0, budget-elapsed), "extended wait")
        require(budget == (0 if ticket in (18,22) else 30000000000), "original budget")
        retry_writer.writerow((directory.name, ticket, budget, elapsed, sent))
    if mode == "control":
        require("_event=" not in raw, "control recorder")
        return
    observed = []
    for group in ("cpu", "owner", "lost"):
        events = [json.loads(line) for line in re.findall(group+r"_event=(\[.*?\])", raw)]
        require(events and [row[0] for row in events] == list(range(1,len(events)+1)), "event gap")
        require(len(set(row[1] for row in events)) == 1, "mixed window")
        ledger(directory, group, events, writer)
        starts = {}
        waiting = None
        for row in events:
            code = row[3] & 65535
            if code == 410:
                ticket, ctx, gen, first, deadline, now, sent, remaining, retry = row[4:13]
                require(waiting is None and remaining == max(0, deadline-now), "wait timing")
                if retry:
                    require(starts[ticket] == (ctx,gen,first,deadline), "deadline changed")
                    observed.append((ticket,sent))
                else:
                    require(ticket not in starts and now == first and deadline-first == sent, "start")
                    starts[ticket] = ctx,gen,first,deadline
                waiting = ticket
            if code == 411:
                require(row[4] == waiting, "wait completion")
                waiting = None
        require(waiting is None, "wait end")
    require(observed == [(row[0],row[3]) for row in retries], "owner / observer mismatch")


def predicate_tests(root, directory, output):
    # Negative predicate inputs only. Never signal a process owning a child.
    status = subprocess.run([root/"parent", "--test-terminal-signal"], env={}).returncode
    require(status == -signal.SIGTERM, "signal")
    lines = rows(directory/"parent.log")
    pid = int(lines[0]["parent"])
    for reason, result, index, field in (
        ("signal",status,0,None), ("post_self_failure",1,0,None), ("no_child",0,-4,"wait4"),
        ("no_rss",0,-4,"rss"), ("stdout",0,-3,"eof"), ("stderr",0,-2,"eof"),
        ("missing_self",0,-1,"self_rss"), ("wrong_generation",0,0,"run")):
        case = output/reason
        case.mkdir()
        changed = [row.copy() for row in lines]
        if field:
            del changed[index][field]
        write(case/"pending", {"signal_or_exit":result,"replay":changed})
        require(not complete(result,pid,changed,"normal","control",1), reason)
        try:
            issue(case,{},2,"control","normal")
        except ValueError as error:
            require(str(error) == "frozen", reason)
        else:
            raise ValueError("unsafe continuation")
        write(case/"refused", {"test":reason,"next_run":"frozen"})


def main(root, output):
    output.mkdir()
    limits = boundaries(root)
    images = json.loads((root/"images.json").read_text())
    for path, signature in images.items():
        require(digest(root/Path(path).name) == signature, "image")
    with (output/"objects.csv").open("x") as objects, \
            (output/"sets.csv").open("x") as sets, (output/"retry.csv").open("x") as retry, \
            (output/"matrix.csv").open("x") as summary:
        ow = csv.writer(objects)
        ow.writerow("run name size align slots stride capacity copies observed_per_copy reserved".split())
        sw, rw, mw = csv.writer(sets), csv.writer(retry), csv.writer(summary)
        sw.writerow("run group seq ledger ctx generation phase ticket invalidated live peak slots capacity submissions buffers staging members".split())
        rw.writerow("run ticket budget elapsed sent".split())
        mw.writerow("run P T t_rss p_pre_exit_rss stdout stderr stops err launcher_ns parent_ns".split())
        generation = 0
        for fault in FAULTS:
            for mode in MODES:
                generation += 1
                directory = root/f"{generation:03}-{fault}-{mode}"
                receipt = json.loads((directory/"receipt.json").read_text())
                verify(directory,receipt["status"],receipt["pid"],fault,mode,generation)
                check_objects(root, directory, limits, ow)
                lines = rows(directory/"parent.log")
                t, out, err, p = lines[-4:]
                seal = directory / ("accepted" if fault in SUCCESS else "rejected-closed")
                pre = json.loads(seal.read_text())
                require(pre["files"] == images and pre["generation"] == generation, "unsealed image")
                # Darwin's Mach absolute time and CLOCK_MONOTONIC can have
                # different epochs. Only subtract within each source.
                launcher_ns = receipt["end_ns"] - pre["start_ns"]
                parent_ns = int(p["pre_exit"]) - int(lines[0]["begin"])
                require(min(launcher_ns, parent_ns) > 0, "nonpositive interval")
                mw.writerow((directory.name,receipt["status"],t["exit"],t["rss"],p["self_rss"],
                             out["seen"],err["seen"],p["stops"],p["first"],
                             launcher_ns, parent_ns))
                if fault in ("normal", "eof", "stop", "bad", "late", "last", "short", "intr",
                             "leak", "tail-first", "status-first", "natural"):
                    pairs(directory,mode,sw,rw)
    predicate_tests(root,root/"001-normal-control",output)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
