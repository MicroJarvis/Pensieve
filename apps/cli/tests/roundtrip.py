"""Independent disk, process and trajectory checks for the two public actions."""
import fcntl
import hashlib
import math
import zipfile
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
from threading import Timer

cli, helper, tmp, mode = sys.argv[1:]
root = Path(tmp)
out = Path(os.environ.get("P181_OUTPUT", root / "evidence"))
out.mkdir()
internal = mode == "internal"
pids = set()


def record(table, **fields):
    with (out / (table + ".jsonl")).open("a") as f:
        print(json.dumps(fields), file=f)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tree(folder):
    return {str(f.relative_to(folder)): sha(f.read_bytes()) if f.is_file() else None
            for f in sorted(folder.rglob("*"))}


def generation(path):
    return json.loads((path / "project.json").read_text())["current"]["generation"]


def current(path):
    return path.with_suffix(".pensieve.generations") / f"{generation(path)}.pensieve"


def invoke(entry, path, name, action, reject=None, cut=None):
    token = f"{len(pids):03}-{entry}-{name}"
    file = out / (token + ".action.json")
    file.write_text(json.dumps(action))
    env = os.environ.copy()
    if entry == "studio":
        cmd = [helper, "--exact", "project_roundtrip_metal", "--nocapture", "--test-threads=1"]
        env.update(P181_ACTION=str(file), P181_PROJECT=str(path))
        if cut:
            env.update(P181_INTERACTIVE="1")
    else:
        cmd = [cli, "project", "apply", str(path), str(file)] + (["--interactive"] if cut else [])
    with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as p:
        assert p.pid not in pids
        pids.add(p.pid)
        info = dict(name=token, pid=p.pid, argv=cmd, project=str(path), entry=entry)
        print("RUN181", token, p.pid)
        log = bytearray()
        boundaries = []
        if cut:
            timer = Timer(120, p.kill)
            timer.daemon = True
            timer.start()
            while line := p.stderr.readline():
                log.extend(line)
                if not line.startswith(b'{'):
                    continue
                event = json.loads(line)
                assert event["pid"] == p.pid
                boundaries.append(event)
                if cut in event:
                    p.kill()
                    break
                assert cut == "saved" and event["units"] == 1
                p.stdin.write(b"continue\n")
                p.stdin.flush()
            timer.cancel()
        raw, err = p.communicate(timeout=120)
        (out / (token + ".stderr")).write_bytes(log + err)
        (out / (token + ".stdout")).write_bytes(raw)
        info["exit"] = p.returncode
        if cut:
            record("killed", **info, cut=cut, boundaries=boundaries)
            assert p.returncode == -signal.SIGKILL and cut in boundaries[-1], (raw[-800:], log[-800:])
            return boundaries[-1][cut]
        if entry == "studio":
            assert p.returncode == 0 and b"Studio Project actions click" in err, (raw[-800:], err[-800:])
            raw = raw.split(b"STUDIO181 ")[1].splitlines()[0]
        else:
            assert p.returncode == int(bool(reject)), (raw[-800:], err[-800:])
        v = json.loads(raw)
        record("process", **info, ledger=v["host_gpu"], adapter=v["adapter"], backend=v["backend"],
               internal=v["internal"], status=v["status"], code=v.get("code"))
        assert v["host_gpu"] == [0]*4 and v["pid"] == p.pid and v["internal"] == internal
        assert v["backend"] == "Metal" and v["adapter"].startswith("Apple")
        if reject:
            assert v["status"] == "error" and v["code"] == reject, str(v)[:400]
        else:
            assert v["status"] == "ok", str(v)[:400]
        return v


def train(start, end, cursor=0, child=False, **extra):
    request = dict(action="train", run=20 if child else 10, asset=200 if child else 100,
                   branch="edit-20" if child else "root-10", cursor=cursor, seed=128,
                   to=end, audit=True)
    request["from"] = start
    if not child:
        request["end"] = 1e-6
    if internal:
        request["replace"] = 4
    return dict(request, **extra)


def words(b, fmt="Q"):
    return [n for n, in struct.iter_unpack("<" + fmt, b)]


def fields(b):
    assert b[:8] == b"PCTX\1\0\0\0" and words(b[8:16]) == [len(b)-32]
    assert sha(b[:-32]) == b[-32:].hex()
    result = {}
    i = 16
    while i < len(b)-32:
        key, length = struct.unpack_from("<4sQ", b, i)
        key = key.decode("ascii")
        assert key not in result
        i += 12
        result[key] = b[i:i+length]
        i += length
    assert i == len(b)-32
    return result


def compare(name, reference, observed):
    first = None
    start = observed["from"]
    updates = {u["step"]:u["planes"] for u in observed["updates"]}
    assert list(updates) == list(range(start+1, 9))
    assert [t["step"] for t in observed["trace"]] == list(range(start, 9))
    for t in observed["trace"]:
        step = t["step"]
        ref = reference["trace"][step-1]
        raw = bytes(t["pctx"])
        actual, expected = fields(raw), fields(bytes(ref["pctx"]))
        assert list(actual) == list(expected)
        assert words(actual["STEP"], "I") == words(actual["ADAM"], "I") == words(actual["CURS"]) == [step]
        assert words(actual["SAMP"]) == [t["sample"]] and words(actual["LOSS"], "I") == [t["loss_bits"]]
        for key in ("event", "rates", "next_rates", "visible", "sample", "loss_bits"):
            for row, item in [(actual,t),(expected,ref)]:
                row[key] = json.dumps(item[key], sort_keys=True).encode()
        if step > start:
            assert len(updates[step]) == len(reference["updates"][step-1]["planes"]) == 7
            for row, planes in [(actual,updates[step]),(expected,reference["updates"][step-1]["planes"])]:
                for i, plane in enumerate(planes):
                    row[f"shape{i}"] = json.dumps(plane["shape"]).encode()
                    row[f"update{i}"] = struct.pack(f"<{len(plane['bits'])}I", *plane["bits"])
        for tag, data in actual.items():
            wanted = expected[tag]
            if data != wanted and not first:
                offset = next((i for i,(x,y) in enumerate(zip(data,wanted)) if x!=y), min(len(data),len(wanted)))
                first = dict(step=step, tag=tag, byte=offset, actual=data[offset:offset+8].hex(),
                             expected=wanted[offset:offset+8].hex())
        record("trajectory", case=name, step=step, first=first, sample=t["sample"], loss=t["loss_bits"],
               visible=t["visible"], event=t["event"], ids=words(actual["PIDS"]),
               sampler={k:words(actual[k]) for k in ("HEAD","EPCH","PERM","RNGS","REFN","GENS")},
               fields={k:[sha(expected[k]),sha(data)] for k,data in actual.items()})
        assert not first and t == ref, first
        if internal and step == 4:
            e = t["event"]
            assert e["before"] == [1,2,3,4] and e["after"] == [5,4,1,3]
            assert e["deleted"] == [2] and e["splits"] and e["moved"] > 0
    assert reference["result"] == observed["result"] == observed["trace"][-1]
    print("COMPARE181", name, start, "through 8 first_difference=None")


def checkpoint(path, run, step):
    d = current(path) / f"training/runs/{run}/checkpoints/step_{step}"
    raw = (d/"manifest.json").read_bytes()
    assert sha(raw) == (d/"manifest.sha256").read_bytes().hex()
    m = json.loads(raw)
    assert m["step"] == step and m["identity"]["run"] == str(run)
    assert m["identity"]["asset"] == run*10
    assert [b["file"] for b in m["blocks"]] == ["context.bin","parameters.bin","optimizer.bin"]
    payload = bytearray()
    for block in m["blocks"]:
        b = (d/block["file"]).read_bytes()
        assert len(b)==block["length"] and sha(b)==bytes(block["sha256"]).hex()
        payload.extend(b)
    f = fields(bytes(payload))
    pos = m["position"]
    assert words(f["STEP"],"I") == words(f["ADAM"],"I") == [step] == [pos["training_step"]]
    assert words(f["SAMP"]) == [pos["sample"]] and words(f["LOSS"],"I") == [pos["loss_bits"]]
    topo, data, issued = words(f["GENS"])
    assert pos["version"] == dict(asset=10*run, topology=topo, data=data)
    # Verify #169 Gaussian FP32 lanes independently against selected PCTX.
    asset = current(path)/f"assets/gaussian-{10*run}-{topo}-{data}"
    idx = json.loads((asset/"manifest.json").read_text())
    assert idx["version"] == pos["version"] and idx["last_issued"] == issued
    assert len(idx["chunks"]) == 1 and idx["point_count"] == 4
    chunk = (asset/idx["chunks"][0]["file"]).read_bytes()
    assert sha(chunk) == idx["chunks"][0]["sha256"] and chunk[:8] == b"PNSVGAUS"
    i = 36
    for row, stable in enumerate(words(f["PIDS"])):
        assert words(chunk[i:i+8]) == [stable]
        i += 17
        for key, width in [("TRNS",40),("COEF",48),("OPAC",4)]:
            assert f[key][row*width:(row+1)*width] == chunk[i:i+width]
            i += width
        assert chunk[i:i+16] == bytes(16)
        i += 16
    assert i == len(chunk)
    return pos, bytes(payload)


def cold(entry, path, case, gen, cursor, steps, child=False):
    before = tree(path.parent)
    v = invoke(entry, path, case, dict(action="open", generation=gen))
    assert tree(path.parent) == before
    ws = v["workspace"]
    run = v["runs"][int(child)]
    assert run["steps"] == steps
    active = 20 if child else 10
    assert ws["workflow"]["active_run"] == str(active)
    assert run["config"]["branch"] == ("edit-20" if child else "root-10")
    assert len(v["data"]) == 1 and len(v["data"][0]["references"]) == 5
    assert ws["scene"]["nodes"][0]["kind"]["Instance"]["version"] == dict(asset=100,topology=0,data=2)
    assert len(v["assets"]) == sum(len(r["steps"])+1 for r in v["runs"])
    for r in v["runs"]:
        for step, pos in zip(r["steps"],r["positions"],strict=True):
            assert checkpoint(path,int(r["config"]["run_id"]),step)[0] == pos
    snap = run["positions"][-1]
    last = steps[-1]
    expected = dict(generation=gen,cursor=cursor,training=last,checkpoint=last,
                    undo=list(reversed(range(cursor))),redo=[1] if cursor == 0 else [])
    actual = dict(generation=v["metadata"]["revision"],cursor=ws["history"]["cursor"],
                  training=snap["training_step"],checkpoint=steps[-1],undo=ws["undo"],redo=ws["redo"])
    assert snap["cursor"] == cursor and generation(path) == gen
    assert v["recovery"]["candidates"][0]["healthy"]
    record("alignment", entry=entry, case=case, pid=v["pid"], expected=expected, actual=actual,
           recovery=v["recovery"], active=active, references=ws["protected"], steps=steps)
    print("OPEN181", entry, case, expected, actual)
    assert expected == actual
    return v


def protect(folder, case, operation, keep=lambda k:True):
    def selected():
        return {k:v for k,v in tree(folder()).items() if keep(k)}
    before = selected()
    value = operation()
    after = selected()
    record("isolation", case=case, before=before, after=after)
    assert before and before == after, case
    return value
def run(entry):
    other = "studio" if entry == "cli" else "cli"
    src = root / entry
    src.mkdir()
    data = src / "inputs"
    shutil.copytree(root / "inputs", data)
    original = src / "original.pensieve"
    create = dict(action="create", project_id="project-181", name="Review", input=str(data),
                  run=10, asset=100, steps=8)
    invoke(entry, original, "create", create)
    initial = invoke(entry, original, "initial", train(0, 2, edits=[{"select":1},"undo"]))
    stable = generation(original)
    assert initial["generation"] == stable == 1
    reference = invoke(entry, original, "continuous", train(0,8,preview=True))
    assert reference["trace"][:2] == initial["trace"]
    assert checkpoint(original,10,2)[1] == bytes(initial["result"]["pctx"])
    dest = root / (entry+"-copy")
    path = dest / "project.pensieve"
    protect(lambda: src, "source during Save As", lambda: invoke(entry, original, "save-as",
            dict(action="save_as", destination=str(dest))))
    a, b = tree(current(original)), tree(current(path))
    changed = [k for k in a if a[k]!=b[k]]
    assert a.keys() == b.keys() and set(changed)=={"project.db","datasets/images/dataset.json"}
    inodes = lambda folder: {p.stat().st_ino for p in folder.rglob("*")}
    assert not inodes(dest).intersection(inodes(src))
    record("isolation",case="save-as",before=a,after=b,rebased=changed,shared_inodes=0)
    for locked, free in [(original,path),(path,original)]:
        fd = os.open(locked,os.O_RDONLY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            invoke(other,locked,"busy",train(2,3),reject="checkpoint_busy")
            invoke(entry,free,"independent-writer",dict(action="open",generation=stable))
        finally:
            os.close(fd)
    copy_before = tree(dest)
    invoke(other,original,"change-original",train(2,4,edits=[{"select":2}]))
    assert generation(original)==2 and tree(dest)==copy_before
    assert checkpoint(original,10,4)[0]["cursor"] == 2
    isolated = src.with_name(entry+"-isolated")
    src.rename(isolated)
    sealed = tree(isolated)
    old = cold(other,path,"isolated-cold",1,0,[2])
    assert Path(old["data"][0]["root"]).is_relative_to(dest.resolve())
    assert not original.exists() and not data.exists()
    # SIGKILL only after durable publication, then during the next private write.
    saved = invoke(entry,path,"auto",train(2,3,auto=True,edits=["redo"]),cut="saved")
    assert saved == 2
    confirmed = cold(entry,path,"after-confirmed",2,1,[2,3])
    assert confirmed["recovery"]["candidates"][0]["source"] == "auto"
    assert checkpoint(path,10,3)[1] == bytes(reference["trace"][2]["pctx"])
    pointer = tree(path)
    published = tree(current(path))
    writing = invoke(entry,path,"interrupted",train(3,4,1,auto=True,edits=["undo"]),cut="writing")
    assert writing == 3 and generation(path)==2 and tree(path)==pointer and tree(current(path))==published
    stages = list(path.with_suffix(".pensieve.generations").glob(".writing-*"))
    assert len(stages)==1 and any(f.is_file() for f in (stages[0]/"snapshot.pensieve").rglob("*"))
    record("interruption", entry=entry, proposed=dict(generation=3,cursor=0,undo=[],redo=[1],step=4),
           retained=dict(generation=2,cursor=1,step=3), stage=tree(stages[0]),pointer=pointer)
    restored = cold(other,path,"after-interrupted",2,1,[2,3])
    for key in ["metadata","data","workspace","runs","assets"]:
        assert restored[key] == confirmed[key]
    assert tree(isolated)==sealed
    isolated.rename(src)
    initial_exact = invoke(entry,path,"historical-A",train(2,6))
    assert initial_exact["trace"] == reference["trace"][1:6]
    assert checkpoint(path,10,6)[1] == bytes(reference["trace"][5]["pctx"])
    before_branch = cold(entry,path,"A",3,1,[2,3,6])
    def protect_a(case, action):
        return protect(lambda: current(path),case,action,
                       lambda k:k.startswith(("training/runs/10/","assets/gaussian-100-")))
    branch = protect_a("A during edit",lambda:invoke(entry,path,"branch",dict(action="branch",source=10,
                  step=2,run=20,asset=200,cursor=1,translate=[0.1,0.,0.],seed=128,end=1e-6)))
    assert branch["generation"]==4 and branch["lineage_pinned"] and branch["cursors"]==[1,2,1,2]
    assert branch["retrain"]["lineage"]["history_cursor"]==2
    assert branch["retrain"]["baseline"]["step"]==2
    baseline = current(path) / "training/lineage/run-10/step-2.bin"
    assert sha(baseline.read_bytes()) == branch["retrain"]["baseline"]["checkpoint_sha256"]
    control = invoke(entry,path,"continuous-B",train(0,8,2,True,preview=True))
    first = protect_a("A during B3",lambda:invoke(other,path,"start-B",train(0,3,2,True)))
    assert first["trace"] == control["trace"][:3] and first["lineage_pinned"]
    child = protect_a("A during B8",lambda:invoke(entry,path,"resume-B",train(3,8,2,True)))
    assert child["lineage_pinned"]
    compare(entry+"-B",control,child)
    ws = cold(other,path,"B",6,2,[3,8],True)["workspace"]
    assert ws["workflow"]["retrain"] == branch["retrain"]
    assert ws["history"]["entries"][:1] == before_branch["workspace"]["history"]["entries"]
    assert ws["scene"]["nodes"][0]["kind"]["Instance"]["modifiers"]
    exact = protect(lambda:current(path),"B during parent continuation",
                    lambda:invoke(entry,path,"resume-A",train(2,8)),
                    lambda k:k.startswith(("training/runs/20/","training/lineage/","assets/gaussian-200-","scenes/","history/")))
    compare(entry+"-A",reference,exact)
    assert checkpoint(path,10,8)[0]["cursor"]==0
    assert checkpoint(path,10,8)[1] == bytes(exact["result"]["pctx"])
    assert checkpoint(path,20,8)[1] == bytes(child["result"]["pctx"])
    assert fields(bytes(exact["result"]["pctx"]))["TRNS"] != fields(bytes(child["result"]["pctx"]))["TRNS"]
    final = cold(entry,path,"final",7,2,[3,8],True)
    assert final["workspace"]==ws and final["runs"][0]["steps"]==[2,3,6,8]
    assert tree(src)==sealed
    for key,bad in [("asset",200),("branch","edit-20"),("cursor",2)]:
        before = tree(dest)
        request = train(2,7)
        request[key]=bad
        result = invoke(entry,path,"wrong-"+key,request,reject="checkpoint_"+key)
        after = tree(dest)
        record("negative",entry=entry,key=key,code=result["code"],pid=result["pid"],before=before,after=after)
        assert before==after
    for r in (10,20):
        protect(lambda:dest,"export read-only",lambda:export(entry,path,r))
    if internal:
        bad_export = out / (entry+"-v3")
        rejected = invoke(entry,path,"rotation-limit",dict(action="export",sog_version=3,
                          run=10,step=8,output=str(bad_export)),reject="sog_rotation")
        report=json.loads(rejected["message"])
        assert report["sog"]["max_error"]["rotation_degrees"]>1.2 and not bad_export.exists()
        record("v3-boundary",entry=entry,report=report,committed=False)
    clean = root / (entry + "-portable")
    invoke(other,path,"save-branch",dict(action="save_as",destination=str(clean)))
    portable = clean/"project.pensieve"
    dest.rename(root/(entry+"-offline"))
    assert cold(other,portable,"portable",7,2,[3,8],True)["workspace"]==ws
    proof = invoke(other,portable,"reopen-seal",train(8,8,2,True,preview=True))
    assert proof["lineage_pinned"] and proof["result"]==child["result"]
    # No healthy candidate. Explicit open cannot turn diagnostics into repair.
    (current(portable)/"scenes/main.json").write_bytes(b"damaged")
    protect(lambda:clean,"read-only",lambda:invoke(entry,portable,"damaged",dict(action="open",generation=7),
                                                   reject="checkpoint_invalid"))
    check = subprocess.run([cli,"project","check",str(portable)],capture_output=True,check=False)
    report = json.loads(check.stdout)
    record("diagnostics",entry=entry,code=check.returncode,report=report)
    assert check.returncode == 3 and report["read_only"]


def export(entry,path,run):
    output = out/f"{entry}-run-{run}"
    v = invoke(entry,path,"export",dict(action="export",sog_version=2,run=run,step=8,output=str(output)))
    assert v["format"]=="V2" and v["position"]==checkpoint(path,run,8)[0]
    version = v["position"]["version"]
    header,body = (output/"model.ply").read_bytes().split(b"end_header\n",1)
    assert "asset={asset} topology={topology} data={data}".format(**version).encode() in header
    assert b"exact training resume: forbidden" in header and b"element vertex 4" in header
    assert len(body)==4*4*header.count(b"property float ")
    with zipfile.ZipFile(output/"model.sog") as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        meta=json.loads(z.read("meta.json"))
        assert meta["version"]==2 and meta["count"]==4
    src=v["source"]
    for fmt in ["ply","sog"]:
        report=v[fmt]
        assert report["points"]==src["points"]==4 and report["sh"]==src["sh"]==4
        err=report["max_error"]
        for i,(lo,hi) in enumerate(zip(src["min"],src["max"])):
            a,b=[math.copysign(math.log1p(abs(x)),x) for x in (lo,hi)]
            limit=1e-6 if fmt=="ply" else math.exp(max(abs(a),abs(b)))*math.expm1((b-a)/65535)+1e-5
            assert err["xyz"][i]<=limit and all(abs(report[k][i]-src[k][i])<=limit for k in ("min","max"))
        assert err["rotation_degrees"] <= (0.001 if fmt=="ply" else 1.2)
        assert max(err["sh"],err["log_scale"]) <= (1e-6 if fmt=="ply" else 0.5)
        assert err["opacity"] <= (1e-6 if fmt=="ply" else 1/255)
        assert err["dc_linear"] <= (1e-6 if fmt=="ply" else 0.02)
    record("exports", entry=entry,run=run,files=tree(output),report=v)


for kind in ("cli", "studio"):
    run(kind)
print("ROUNDTRIP181", mode, "processes", len(pids))
