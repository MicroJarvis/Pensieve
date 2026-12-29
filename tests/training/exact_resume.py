"""Drive real CLI children and compare PCTX independently of the Rust validators."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

cli, helper, location, mode = sys.argv[1:]
project = Path(location)
internal = mode == "internal"
root = project.parent
output = Path(os.environ.get("P180_OUTPUT", root / "evidence"))
output.mkdir()
pids = set()
planes = "transform sh opacity sh_square weight visibility radius".split()
moments = "MEAT MEAC MEAO VART VARC VARO".split()
fp32 = set(moments + "LOSS TRNS COEF OPAC WGHT VISA RADI PRET PREC PREO POST POSC POSO".split())
words = set("VIEW SIZE BBOX SHLV CURS PARN REFN EPCH RETI RNGS HEAD NATV PERM GENS PIDS SAMP".split())


def record(name, obj):
    with (output / (name + ".jsonl")).open("a") as f:
        print(json.dumps(obj), file=f)


def digest(data):
    return hashlib.sha256(data).digest()


def run(path, branch, start, end, name, seed=128, replace=internal, reject=None):
    action = "resume" if start else "publish"
    args = [cli, "checkpoint", action, str(path), str(branch), str(10 * branch),
            str(start), str(end), "--audit", "--seed", str(seed)]
    args += ["--store", str(root / "sealed")] if branch == 20 else ["--end", "1e-6"]
    if replace:
        args += ["--replace", "4"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        raw, err = p.communicate()
        (output / (name + ".stderr")).write_bytes(err)
        v = json.loads(raw)
        record("process", dict(name=name, argv=args, pid=p.pid, rc=p.returncode,
                               adapter=v["adapter"], ledger=v["host_gpu"]))
        print("CLI180", name, p.pid, args, v["host_gpu"], v.get("message"))
        assert p.pid not in pids
        pids.add(p.pid)
    (output / (name + ".json")).write_bytes(raw)
    assert v["host_gpu"] == [0]*4
    if reject:
        assert p.returncode == 1 and v["code"] == reject, str(v)[:500]
        return
    assert p.returncode == 0 and v["pid"] == p.pid and v["status"] == "ok", str(v)[:500]
    assert v["lineage_pinned"] == (branch == 20)
    assert v["adapter"].startswith("Apple") and v["run"] == branch
    assert v["from"] == start and v["published"] == (start == 0)
    assert [t["step"] for t in v["trace"]] == list(range(max(1, start), end+1))
    assert [u["step"] for u in v["updates"]] == list(range(start+1, end+1))
    assert v["result"] == v["trace"][-1]
    generation = json.loads((path / "project.json").read_text())["current"]["generation"]
    base = path.with_suffix(".pensieve.generations") / f"{generation}.pensieve"
    folder = base / f"training/runs/{branch}/checkpoints/step_{start or end}"
    disk = b"".join((folder / (k+".bin")).read_bytes() for k in ("context","parameters","optimizer"))
    assert disk == bytes(v["trace"][0 if start else -1]["pctx"])
    (output / (name+".manifest.json")).write_bytes((folder / "manifest.json").read_bytes())
    return v


def blocks(raw):
    """Length-delimited, ordered fields. Never compare only the trailing digest."""
    assert raw[:8] == b"PCTX\x01\x00\x00\x00"
    assert int.from_bytes(raw[8:16], "little") == len(raw)-32
    assert raw[-32:] == digest(raw[:-32])
    pos, fields = 16, {}
    while pos < len(raw)-32:
        tag, size = struct.unpack_from("<4sQ", raw, pos)
        key = tag.decode("ascii")
        assert key not in fields
        pos += 12
        fields[key] = raw[pos:pos+size]
        pos += size
    assert pos == len(raw)-32
    return fields


def unpack(data, fmt="Q"):
    return [x for x, in struct.iter_unpack("<"+fmt, data)]


def snapshot(name, t, update):
    raw = bytes(t["pctx"])
    f = blocks(raw)
    assert bytes(t["pctx_sha256"]) == raw[-32:]
    step = t["step"]
    assert unpack(f["STEP"], "I") == unpack(f["ADAM"], "I") == unpack(f["CURS"]) == [step]
    assert unpack(f["SAMP"]) == [t["sample"]] and unpack(f["LOSS"], "I") == [t["loss_bits"]]
    assert unpack(f["SEEN"], "I") == [t["visible"]]
    assert unpack(f["HEAD"]) == [step, step % 4] and unpack(f["EPCH"]) == list(divmod(step, 4))
    seed, draws, state = unpack(f["RNGS"])
    assert draws == 3 and (state, unpack(f["PERM"])) == shuffle(seed, step // 4)
    slot = shuffle(seed, (step - 1) // 4)[1][(step - 1) % 4]
    assert t["sample"] == unpack(f["VIEW"])[slot]
    assert len(f["VARC"]) == 4 * len(unpack(f["PIDS"]))
    assert len(t["rates"]) == 6 and (t["next_rates"] is None) == (step == 8)
    event = t["event"]
    ids = unpack(f["PIDS"])
    if internal and step >= 4:
        assert event["step"] == 4 and event["before"] == [1, 2, 3, 4]
        assert event["after"] == ids == [5, 4, 1, 3]
        assert event["issued"] == [4, 5] and event["deleted"] == unpack(f["RETI"]) == [2]
        assert event["splits"] == [[unpack(f["PARN"])[0], 5]]
        assert event["moved"] == sum(i != x for i, x in enumerate(event["order"])) > 0
        assert unpack(f["GENS"]) == [3, step+4, 5]
        assert unpack(f["REFN"])[6:10] == [1, 1, 0, 1]
        for i, row in enumerate(event["rows"]):
            src, parent = row["from"]
            assert row["to"] == [i, ids[i]] and event["before"][src] == parent
            assert i in event["old_to_new"][src]
            assert parent == (event["splits"][0][0] if row["role"] == "Child" else ids[i])
            if step == 4 and row["role"] != "Survivor":
                for field in moments:
                    width = len(f[field]) // len(ids)
                    assert f[field][i*width:(i+1)*width] == bytes(width)
        if step == 4:
            assert all(not any(f[k]) for k in ("WGHT", "VISA", "RADI"))
        record("events", dict(case=name, observed_at=step, **event))
    else:
        assert event is None and ids == [1, 2, 3, 4] and "RETI" not in f
        assert unpack(f["GENS"]) == [0, step, 4]
    record("steps", dict(case=name, step=step, digest=raw[-32:].hex(), dataset=f["DATA"].hex(),
                         binding=f["RUNS"].hex(), loss=unpack(f["LOSS"], "f")[0],
                         sample=t["sample"], visible=t["visible"], rates=t["rates"],
                         next_rates=t["next_rates"], ids=ids, generation=unpack(f["GENS"]),
                         sampler={k: unpack(f[k]) for k in ("VIEW","CURS","HEAD","EPCH","PERM","RNGS","NATV","REFN")}))
    # Check every serialized byte, plus the actual diagnostic update and event.
    result = {"header": raw[:16], **f}
    for key in ("event", "rates", "next_rates"):
        result[key] = json.dumps(t[key], sort_keys=True).encode()
    if update is not None:
        assert len(update) == len(planes)
        for key, plane in zip(planes, update):
            bits = plane["bits"]
            assert math.prod(plane["shape"]) == len(bits)
            result["update."+key+".shape"] = json.dumps(plane["shape"]).encode()
            result["update."+key] = struct.pack("<%dI" % len(bits), *bits)
    return result


def states(name, run):
    updates = {u["step"]: u["planes"] for u in run["updates"]}
    return {t["step"]: snapshot(name, t, updates.get(t["step"])) for t in run["trace"]}


def compare(name, ref, observed, start):
    """One locator for positive and negative runs. Order is step, field, lane."""
    differences = []
    for step, fields in observed.items():
        expected = {k: v for k, v in ref[step].items()
                    if step != start or not k.startswith("update.")}
        assert list(expected) == list(fields)
        for tag, actual in fields.items():
            wanted = expected[tag]
            changed = actual != wanted
            record("fields", dict(case=name, step=step, field=tag, size=len(actual),
                                  reference=digest(wanted).hex(), observed=digest(actual).hex(),
                                  different=changed))
            if not changed:
                continue
            width = 8 if tag in words else 4 if tag in fp32 or tag in ("STEP", "ADAM", "SEEN") else 1
            offset = next((i for i, (x, y) in enumerate(zip(wanted, actual)) if x != y),
                          min(len(wanted), len(actual)))
            lane = offset // width
            region = slice(lane*width, (lane+1)*width)
            diff = dict(step=step, field=f"{tag}[{lane}]", byte=offset,
                        expected=wanted[region].hex(), actual=actual[region].hex())
            if tag in fp32:
                diff["abs_error"] = abs(unpack(wanted[region], "f")[0] - unpack(actual[region], "f")[0])
            differences.append(diff)
    report = dict(case=name, steps=list(observed), differences=len(differences),
                  first=next(iter(differences), None),
                  first_update=next((d for d in differences if d["step"] > start and
                                     d["field"].split("[")[0] in ("SAMP", "LOSS", "TRNS", "COEF", "OPAC")), None))
    record("comparison", report)
    print("COMPARE180", json.dumps(report))
    return report


def encode(fields):
    body = b"".join(struct.pack("<4sQ", k.encode(), len(v)) + v for k, v in fields.items())
    body = struct.pack("<4sIQ", b"PCTX", 1, len(body)+16) + body
    return body + digest(body)


def shuffle(seed, epoch):
    # Recompute a *consistent* alternate RNG state for a separate target.
    mask = (1 << 64)-1
    state = seed ^ (epoch*0xd1342543de82ef95 & mask)
    order = list(range(4))
    for i in range(3, 0, -1):
        state = (state + 0x9e3779b97f4a7c15) & mask
        z = ((state ^ (state >> 30))*0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27))*0x94d049bb133111eb) & mask
        j = ((z ^ (z >> 31))*(i+1)) >> 64
        order[i], order[j] = order[j], order[i]
    return state, order


def inject(name, fields, expected, seed=128):
    path = root / (name+".pensieve")
    shutil.copytree(clean, path)
    raw = encode(fields)
    (root / "fault.pctx").write_bytes(raw)
    (output / (name+".pctx")).write_bytes(raw)
    env = dict(os.environ, P180_FAULT=str(path), P180_EXPECT=expected, P180_SEED=str(seed))
    args = [helper, "--exact", "exact_resume_metal", "--test-threads=1", "--nocapture"]
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        log = p.communicate()[0]
        (output / (name+".log")).write_bytes(log)
        print("FAULT180", name, expected, p.pid, p.returncode)
        assert p.returncode == 0 and b"RELEASE180 [0, 0, 0, 0]" in log, log[-1200:]
        assert p.pid not in pids
        pids.add(p.pid)
        record("process", dict(name=name, argv=args, pid=p.pid, rc=p.returncode,
                               expected=expected, seed=seed, ledger=[0]*4))
    return path


def negatives(raw, ref):
    base = blocks(raw)
    assert encode(base) == raw
    for tag, expected in [("GENS","Contract(Generation)"), ("PIDS","Contract(Identity)"),
                          ("RNGS","Rng"), ("CONF","Contract(Configuration)")]:
        bad = bytearray(base[tag])
        if tag == "CONF":
            bad[-5] = 2 if internal else 3  # growth-only vs replacement, or Fixed vs replacement
        else:
            bad[0] ^= 1
        inject("bad-"+tag, {**base, tag:bytes(bad)}, expected)
    if internal:
        inject("retired", dict(base, RETI=struct.pack("<Q", 3)), "Contract(Identity)")
    missing = base.copy()
    del missing["RETI" if internal else "RNGS"]
    inject("missing", missing, "Layout")

    # Preserve the entire first epoch. The new seed changes the first draw of epoch 1.
    alt = next(i for i in range(10000) if shuffle(i, 0)[1] == shuffle(128, 0)[1]
               and shuffle(i, 1)[1][0] != shuffle(128, 1)[1][0])
    state, order = shuffle(alt, 1)
    rng = dict(base, RNGS=struct.pack("<3Q", alt, 3, state), PERM=struct.pack("<4Q", *order))
    inject("wrong-binding", rng, "Rng")
    # Perturb the first moment of a surviving row, never the reset parent or child.
    row = unpack(base["PIDS"]).index(1)
    momentum = bytearray(base["MEAT"])
    pos = row * 40
    struct.pack_into("<f", momentum, pos, struct.unpack_from("<f", momentum, pos)[0]+0.125)
    for name, changed, seed, tag in [("sampler", rng, alt, "RNGS"),
                                     ("moment", dict(base, MEAT=bytes(momentum)), 128, "MEAT")]:
        path = inject(name, changed, "publish", seed)
        v = run(path, 10, 4, 8, "negative-"+name, seed)
        result = compare(name, ref, states(name, v), 4)
        assert result["first"]["step"] == 4 and result["first"]["field"].startswith(tag+"[")
        assert result["first_update"]["step"] == 5
        assert result["first_update"]["field"].startswith("SAMP" if name == "sampler" else "TRNS")


def migration(branch, reference):
    """Read the same real update with the optional refinement disabled."""
    control = root / f"plain-{branch}.pensieve"
    shutil.copytree(clean, control)
    fixed = run(control, branch, 0, 4, f"plain-{branch}", replace=False)
    assert fixed["updates"] == reference["updates"][:4]
    before = blocks(bytes(fixed["result"]["pctx"]))
    current = reference["trace"][3]
    after = blocks(bytes(current["pctx"]))
    for src, dst in zip(("TRNS","COEF","OPAC"), ("PRET","PREC","PREO")):
        assert before[src] == after[dst]
    for row in current["event"]["rows"]:
        for key in moments:
            width = len(before[key]) // 4
            i, j = row["from"][0], row["to"][0]
            src = before[key][i*width:(i+1)*width]
            dst = after[key][j*width:(j+1)*width]
            assert dst == (src if row["role"] == "Survivor" else bytes(width))
            record("migration", dict(branch=branch, field=key, row=row,
                                     before=src.hex(), after=dst.hex()))


def sealed():
    return {str(p.relative_to(root)): digest(p.read_bytes()).hex()
            for p in (root / "sealed").rglob("*") if p.is_file()}


clean = project
original = sealed()
record("lineage", original)
for branch in (10, 20):
    label = f"ref-{branch}"
    reference = run(shutil.copytree(clean, root / (label+".pensieve")), branch, 0, 8, label)
    ref = states(label, reference)
    if branch == 10:
        negatives(bytes(reference["trace"][3]["pctx"]), ref)
    if internal:
        migration(branch, reference)
    # Before the operation, at the reset, and after another optimizer update.
    for cut in (3, 4, 5):
        pair = shutil.copytree(clean, root / f"pair-{branch}-{cut}.pensieve")
        for start, end, group in [(0, cut, "pub"), (cut, 8, "cold")]:
            label = f"{group}-{branch}-{cut}"
            current = run(pair, branch, start, end, label)
            result = compare(label, ref, states(label, current), start)
            assert not result["differences"], result
        if internal and cut == 3:
            run(pair, branch, cut, 8, f"wrong-policy-{branch}", replace=False,
                reject="checkpoint_incompatible")
assert original == sealed()
print("EXACT180 PASS", mode, len(pids))
