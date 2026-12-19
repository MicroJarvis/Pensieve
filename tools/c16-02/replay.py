"""Recompute the sealed CPU evidence directly from per-run records."""
import csv
import io
import sys
from pathlib import Path
if __name__=='__main__':
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import budget
import semantics
import json
from pathlib import Path
import re

import evidence as ev
from evidence import FAULTS, MODES, SUCCESS, digest, require, rows


def boundaries(root):
    budget.runtime(root)
    cap = 2**32
    # Independent wide arithmetic. Each underlying store is counted once.
    totals = {}
    limits = {}
    with io.StringIO(budget.bounded(budget.CONTRACT, 16384).decode("ascii")) as source:
        for row in csv.DictReader(source, delimiter="\t"):
            group = row["group"]
            factors = [int(row[key]) for key in ("stride", "capacity", "copies")]
            require(min(factors) >= 0 and row["name"] not in limits, row)
            limits[row["name"]] = factors
            totals[group] = totals.get(group, 0) + factors[0] * factors[1] * factors[2]
    require(len(limits) == 162, "missing reservation")
    for row in budget.signed_rows('reserves.tsv'):
        size,slots,copies,alignment = (int(row[k]) for k in ('stride','capacity','copies','align'))
        require(size%alignment==0 and 0<size*slots*copies<=cap,'reserve')
        totals[row['group']]+=size*slots*copies
    require(totals.pop("V3S") <= totals["V3"], "control slice")
    require(totals.pop("V5S") <= 262144, "stream slice")
    expected = list(totals.values())
    require(sum(expected) <= cap, "K")
    with io.StringIO(budget.bounded(root / "capacity.csv", 16384).decode("ascii")) as source:
        table = list(csv.DictReader(source))
    require(len(table) == len(MODES) * len(expected), "capacity rows")
    for mode in MODES:
        part = [row for row in table if row["mode"] == mode]
        require([row["item"] for row in part] == list(totals), "category order")
        require([int(row["bytes"]) for row in part] == expected, "missing category")
        for index, row in enumerate(part, 1):
            require(int(row["remaining"]) == cap - sum(expected[:index]), row)
    with io.StringIO(budget.bounded(root / "edges.csv", 16384).decode("ascii")) as source:
        edges = list(csv.reader(source))[1:]
        require(len(edges) == 34, "missing total edge")
        for other, size, unit, accepted in edges:
            other, size, unit = int(other), int(size), int(unit)
            total = other + size + (-size % unit)
            require((min(other, size) >= 0 and total <= cap) == bool(int(accepted)), total)
    with io.StringIO(budget.bounded(root / "physical.csv", 16384).decode("ascii")) as source:
        physical = list(csv.reader(source))[1:]
        require(len(physical) == 10, "missing slot edge")
        for row in physical:
            old, new, delta, accepted = map(int, row)
            require((old+new <= 512 and delta <= 32) == bool(accepted), row)


    return limits


def check_objects(root, directory, limits, writer):
    budget.runtime(root)
    observed = {}
    path = directory / "objects.tsv"
    for name,item in ev.object_rows(path):
        observed[name]=item
    observed["object_log"] = 1, 1, path.stat().st_size
    require(observed.keys() == limits.keys(), "missing physical record")
    abi = {}
    for line in budget.bounded(root/'abi.txt',16384).decode('ascii').splitlines():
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
    require(observed['overflow_tail'][2] == max(0,int(err['seen'])-16777216), 'excess tail')
    require(observed['stderr_queue'][2] == min(int(err['seen']),16777216), 'stderr queue')
    require(observed['ack_queue'][2] == int(last['writes']), 'ACK writes')
    require(observed['csv_fields'][2] == ev.csv_width(root), 'CSV width')
    require(observed['journal'][2] == (16384 if (directory/'owner.state').exists() else 0), 'journal reservation')
    require(observed['proof_file'][2] == (131072 if (directory/'owner.proof').exists() else 0), 'proof reservation')
    require(observed["exception"] == (64, 16, 1), "exception layout")
    require(0 <= int(last["stops"]) <= 8, "ACK queue")
    for key, (width, slots, copies) in limits.items():
        size, alignment, count = observed[key]
        require(0 < size <= width and 0 <= count <= slots and alignment > 0 and
                alignment & (alignment - 1) == 0 and size % alignment == 0, key)
        if writer is None:
            continue
        writer.writerow((directory.name, key, size, alignment, count, width, slots, copies,
                         size * count, width * slots * copies))


def ledger(directory, group, events, writer):
    identity = None
    labels = set()
    original = {}
    freed = set()
    for snapshot in semantics.snapshots(events):
        phase, ticket, origin, ctx, gen, lost, live, limit, idle, peak, commands, slots = snapshot[510][0]
        if identity is None:
            identity = origin, ctx, gen
        require(identity == (origin, ctx, gen) and origin and gen == 1, "ledger changed")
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


@semantics.work_scope()
def verify_run(root,directory,registry,seal,original=None,controlled=False):
    budget.runtime(root)
    original=original or root
    result,_,_=ev.judge(root,directory,registry,seal,original,controlled)
    return {'proposed':result,'visible':seal!=root/'pending','external':'unconfirmed','launch':False}


def mapping(root,registry,source):
    budget.runtime(root)
    require(root==root.resolve(strict=True) and registry==registry.resolve(strict=True),'root alias')
    batch=ev.record(registry/'batch')
    original=Path(batch['root'])
    require(original.is_absolute() and '..' not in original.parts and batch['authority'] in ('task','audit'),'original root')
    require((source is None and root==original) or (source==original and root!=source), 'explicit original root required')
    return original


@semantics.work_scope()
def main(root, registry, output, source, controls):
    budget.runtime(root)
    if not (registry/'batch').exists():
        raise ValueError('legacy/unanchored: observation only, unresolved')
    original=mapping(root,registry,source)
    require(not output.resolve().is_relative_to(root) and not output.resolve().is_relative_to(registry),'output location')
    require(not (root/'pending').exists(),'unresolved')
    batch,tail=ev.visible(root,registry,42,original,True)
    require(batch['cases']==ev.CASES and batch['build']==ev.build(root),'formal batch')
    require({p.name for p in registry.iterdir()}=={'batch','complete'}|{f'{i:03}.{ext}' for i in range(1,43)
            for ext in ('start','receive','done')},'unresolved registry')
    require({p.name for p in root.iterdir()}==set(batch['build'])|{
            f'{i:03}-'+case.replace('/','-') for i,case in enumerate(ev.CASES,1)},'batch members')
    negative=ev.record(controls/'launcher.json')
    require(negative=={name:'frozen' for name in ('signal','post_self_failure','no_child','no_rss','stdout','stderr','missing_self','wrong_generation')},'launcher controls')
    for name in negative:
        require(ev.record(controls/name/'refused')=={'test':name,'next_run':'frozen'}, 'control result')
    output.mkdir()
    budget.check_abi(root)
    limits = boundaries(root)
    images = ev.read(root/'images.json')
    for path, signature in images.items():
        require(digest(root/Path(path).name) == signature, "image")
    with budget.opened(output/"objects.csv", "x") as objects, \
            budget.opened(output/"sets.csv", "x") as sets, budget.opened(output/"retry.csv", "x") as retry, \
            budget.opened(output/"matrix.csv", "x") as summary:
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
                receipt = ev.read(directory/'receipt.json',4096)
                require((receipt['name'],receipt['mode'],receipt['generation']) == (fault,mode,generation), 'receipt identity')

                lines = rows(directory/"parent.log")
                t, out, err, p = lines[-4:]
                seal = directory / ("accepted" if fault in SUCCESS else "rejected-closed")
                require(seal.name==budget.BRANCHES[fault,mode]['expected'], 'visible chain')
                check_objects(root, directory, limits, ow)
                pre = ev.read(seal,8192)
                require(pre["files"] == images and pre["generation"] == generation, "unsealed image")
                # Darwin's Mach absolute time and CLOCK_MONOTONIC can have
                # different epochs. Only subtract within each source.
                launcher_ns = ev.interval(pre['start_ns'],receipt['end_ns'],36000000000,'launcher interval')
                parent_ns = ev.interval(int(lines[0]['begin']),int(p['pre_exit']),35000000000,'parent interval')
                require(min(launcher_ns, parent_ns) > 0, "nonpositive interval")
                mw.writerow((directory.name,receipt["status"],t["exit"],t["rss"],p["self_rss"],
                             out["seen"],err["seen"],p["stops"],p["first"],
                             launcher_ns, parent_ns))
                if t["exit"] == "0":
                    state = budget.bounded(directory/'owner.state',16384).decode('ascii')
                    for line in state.splitlines():
                        if line.startswith('retry '):
                            rw.writerow([directory.name,*re.findall(r'=([0-9]+)',line)])
                    if mode == 'layout':
                        for group, events in semantics.read_events(directory).items():
                            ledger(directory, group, events, sw)
        for table in (summary, retry, sets, objects):
            budget.perform('flush', table.flush)
    require(ev.visible(root,registry,42,original,True)==(batch,tail),'readback changed')
    print('verified 42/42, 8 controls, visible',tail,'external=unconfirmed launch=false')


if __name__ == '__main__':
    budget.runtime()
    parser=argparse.ArgumentParser()
    for name in ('root','registry','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--from-root',type=Path,action='append')
    parser.add_argument('--controls',type=Path)
    args=parser.parse_args()
    require(not sys.flags.optimize and len(args.from_root or [])<=1,'mapping count')
    main(args.root,args.registry,args.output,(args.from_root or [None])[0],args.controls or args.root.parent/'regress')
