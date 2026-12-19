"""Shared fixed-source CPU evidence checks. No command execution or publication."""
import hashlib
import json
import os
from pathlib import Path
import re
import io
import stat
from types import SimpleNamespace, MappingProxyType

import sys
import struct

import budget
import semantics

TEST = "gpu_raster_vjp::option1_verify::window"
FAULTS = ("normal", "eof", "stop", "bad", "late", "last", "out", "err", "both",
          "congest", "short", "limit", "full", "intr", "early", "leak", "tail-first",
          "status-first", "natural", "dup", "exec")
MODES = ("control", "layout")
SUCCESS = {"normal", "short", "intr", "tail-first", "status-first"}
EARLY = {"early": 73, "dup": 75, "exec": 76}


def require(condition, field):
    if not condition:
        raise ValueError(field)


def encode(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode('ascii')


def parse(raw):
    def unique(items):
        result = dict(items)
        require(len(result)==len(items), 'duplicate field')
        return result
    return json.loads(raw,object_pairs_hook=unique)


def read(path, limit=16384):
    return parse(budget.bounded(path,limit))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    if isinstance(path, Frozen):
        return sha(path.data)
    return budget.fingerprint(path)


def regular(path):
    info=path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink==1 and path.resolve()==path, 'file identity '+path.name)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def capture(path, maximum):
    identity=regular(path)
    value=budget.bounded(path,maximum)
    require(regular(path)==identity, 'unstable '+path.name)
    return value, identity


class Frozen:
    """Read-only leaf or directory backed by the exact received bytes."""
    def __init__(self, name, files, leaf=None):
        self.name=name
        self.files=files
        self.leaf=leaf

    def __truediv__(self, name):
        return Frozen(name,self.files,name)

    @property
    def data(self):
        return self.files[self.leaf]

    def exists(self):
        return self.leaf in self.files

    def open(self,mode,buffering=0):
        require(mode=='rb','read only')
        return io.BytesIO(self.data)

    def stat(self):
        return SimpleNamespace(st_size=len(self.data))

    def read_text(self):
        return self.data.decode('ascii')


LIMITS = {'owner.out':16777216,'owner.err':16777216,'owner.proof':131072,
          'owner.state':16384,'objects.tsv':16384,'parent.log':12288,'receipt.json':4096,
          'source.id':64,'first.error':4096}
TERMINALS = {'accepted','rejected-closed'}
POST = TERMINALS | {'decision.json','difference.json','refusal.json'}


def snapshot(directory, seal):
    require(directory.resolve()==directory and directory.is_dir(),'run directory')
    names={item.name for item in directory.iterdir()} - POST
    require(names<=LIMITS.keys(), 'unregistered member')
    data={}
    identities={}
    for name in sorted(names | {'pending'}):
        path=seal if name=='pending' else directory/name
        data[name],identities[name]=capture(path,LIMITS.get(name,8192))
    manifest={key:[len(value),sha(value)] for key,value in data.items()}
    return Frozen(directory.name,MappingProxyType(data)),manifest,identities


def argv(root, mode, fault, generation):
    args=[str(root/'parent'),str(root/'leaf'),mode,fault,str(generation)]
    leaf=[args[1],'--ignored','--exact',TEST,'--test-threads=1','--nocapture']
    env=['C16_MODE='+mode,'C16_FAULT='+fault,'C16_RUN='+str(generation)]
    vectors={}
    size=8  # empty P environment still has its terminal pointer
    for key,items in [('P',args),('T',leaf),('env',env)]:
        raw=b''.join(word.encode('ascii')+b'\0' for word in items)
        size+=len(raw)+8*(len(items)+1)
        vectors[key]=raw.hex()
    require(size<4096,'argv budget')
    return args,vectors,size


def rows(path):
    raw=budget.bounded(path,12288).decode('ascii')
    require(raw.endswith('\n') and len(raw.splitlines())<=24,'parent log capacity')
    result=[]
    for line in raw.splitlines():
        require(0<len(line)<512 and re.fullmatch(r'\w+=\S+(?: \w+=\S+)*',line),'log encoding')
        fields=[part.split('=',1) for part in line.split()]
        require(len(dict(fields))==len(fields)<=20,'duplicate parent field')
        result.append(dict(fields))
    return result


def first_error(directory, lines, fault, generation):
    head,tail=lines[0],lines[-1]
    first=int(tail['first'])
    failed=fault not in SUCCESS
    require(tail['io']=='0' and failed==bool(first), 'parent persistence')
    records=[r for r in lines if 'cause' in r]
    require(len(records)==int(failed) and (directory/'first.error').exists()==failed,'first.error presence')
    require(len(lines)==6+int(tail['stops'])+int(failed),'parent row set')
    if not failed:
        return
    row=records[0]
    expected_phase = ('checkpoint' if fault in ('eof','stop','late','bad','last','first-fail')
                      else 'save' if fault in ('limit','full') else 'main')
    require(row==lines[-5] and row['cause']==row['first']==str(first) and row['phase']==expected_phase
            and row['run']==str(generation) and row['parent']==head['parent'] and row['points']==tail['stops'], 'cause identity')
    require(int(head['begin'])<=int(row['ns'])<=int(tail['pre_exit']), 'cause time')
    for key,index in [('out',-3),('err',-2)]:
        require(0<=int(row[key])<=int(lines[index]['seen']), 'cause offset')
    if row['phase']=='checkpoint':
        point=lines[1+int(row['points'])]
        require((row['out'],row['err'])==(point['out'],point['err']) and int(row['ns'])>=int(point['at']), 'cause checkpoint')
    expected=(' '.join(k+'='+row[k] for k in 'first points out err phase ns run parent'.split())+'\n').encode()
    body=budget.bounded(directory/'first.error',4096)
    require(row['open']==row['sync']==row['close']=='0' and int(row['valid'])==len(body), 'cause persistence')
    if fault=='first-fail':
        require((row['wrote'],row['error'],body)==('-1','9',b''),'injected EBADF')
    else:
        require(row['error']=='0' and int(row['wrote'])==len(body) and expected==body,'first.error bytes')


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
    schemas = {
        'run':'run mode fault parent child begin control blocks disk exception alignment abi',
        'role':'role argc env run target attempted',
        'point':'point label ns out err sent byte error fifo at',
        'cause':'cause first points out err phase ns run parent open wrote error valid sync close',
        'stage':'stage errno wait4 raw exit signal rss',
        'stream':'stream reads seen saved first_lost eof',
        'pre_exit':'pre_exit self_rss first ack_closes stops short intr writes io',
    }
    for fields in lines:
        require(list(fields)==schemas[next(iter(fields))].split(), 'parent field set')
        for key,value in fields.items():
            if key not in ('mode','fault','abi','role','target','attempted','label','phase'):
                require(str(int(value))==value and -1<=int(value)<2**64, 'parent integer '+key)
    require(lines[0]['control']=='976' and lines[0]['abi']=='8/16384/256/4/4/8/8/1/1','C layout')
    require(len(lines) <= 24 and all(len(line) <= 20 for line in lines), "parent rows")
    budget.check_object("parent", 1, 1, int(lines[0]["control"]))
    budget.check_object("blocks", 1, 1, int(lines[0]["blocks"]) // 2)
    budget.check_object("exception", int(lines[0]["exception"]), int(lines[0]["alignment"]), 1)
    require(complete(status, pid, lines, fault, mode, generation), "incomplete terminal")
    require(int(lines[0]["exception"]) == 64 and int(lines[0]["alignment"]) == 16, "C ABI")
    terminal, out, err, last = lines[-4:]
    first_error(directory, lines, fault, generation)
    require(int(last['stops']) == int(budget.BRANCHES[fault,mode]['ack_points']), 'point count')
    require(lines[0]['child'] != str(pid) and pid>0, 'direct child')
    for item, name in ((out, "owner.out"), (err, "owner.err")):
        size = (directory / name).stat().st_size
        require(size == int(item["saved"]) <= 16777216, name)
        ceiling = 16777216 + (32768 if name == "owner.err" else 0)
        require(size <= int(item["seen"]) <= ceiling, "stream count")
        require(0<=int(item['reads'])<=int(item['seen']) and (int(item['reads'])==0)==(int(item['seen'])==0), 'reads')
        if int(item['seen']) == size:
            require(item['first_lost']=='-1', 'false gap')
        if int(item["seen"]) != size:
            require(fault in ("limit", "full") and int(item["first_lost"]) == size, "gap")
    require(all(int(point["point"]) == index for index,point in
                enumerate((line for line in lines if "point" in line), 1)), "checkpoint order")
    if fault in ('dup','exec','early'):
        require(int(out['seen'])==(64 if fault=='early' else 0) and int(err['seen'])==0 and last['writes']=='0', 'pre-owner streams')
    if fault in ("exec", "dup"):
        require(int(terminal["stage"]) == EARLY[fault] and int(terminal["errno"]) == (9 if fault=="dup" else 2) and last["first"]=="10", "exec failure")
        require(not (directory/"owner.state").exists(), "unexpected handshake")
        return
    require(terminal["stage"] == terminal["errno"] == "0", "startup failure")
    journal = budget.bounded(directory / "owner.state", 16384).decode("ascii")
    require(journal.startswith(f"start run={generation} mode={mode} fault={fault} pid={lines[0]['child']} "), "handshake")
    if fault == "early":
        semantics.origin(directory,journal,lines)
        require(len(journal.splitlines())==3 and journal.endswith("early no_owner=1\n") and last['first']=='10', "early child")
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


    semantics.proof(directory, mode, fault, journal, lines)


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


def account(root, directory, measured, arguments, cases, original, seal):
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
    pending = seal
    log_size = (directory / "parent.log").stat().st_size
    abi = budget.bounded(root / "abi.txt", 16384)
    # The launcher limits names before creating a directory or starting P.
    longest = max(len(os.fsencode(original/directory.name/name))+1 for name in directory.files if name not in ('objects.tsv','pending'))
    fields = sum(len(row) for row in lines)
    require(max(map(len, lines)) <= 20 and fields <= 256, "field slots")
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
        "launcher_records": max(len(line) for line in budget.bounded(directory / "parent.log", 12288).splitlines()),
        "launcher_cases": max(map(sys.getsizeof, cases)),
        "csv_fields": csv_width(root),
        "files": max((root / name).stat().st_size for name in
                     ("capacity.csv", "edges.csv", "physical.csv", "images.json")),
        "parent_log": max(len(line) + 1 for line in budget.bounded(directory / "parent.log", 12288).splitlines()),
        "receipt": (directory / "receipt.json").stat().st_size, "pending": pending.stat().st_size,
        "journal": 16384 if journal.exists() else 0, "stdout_queue": int(out["seen"]),
        "stderr_queue": min(int(err["seen"]), 16777216),
        "overflow_tail": max(int(err["seen"]) - 16777216, 0),
        "ack_queue": int(last["writes"]), "stdio": 8192,
        "schema_bytes": budget.CONTRACT.stat().st_size,
        "schema_objects": max(sys.getsizeof(k) + sys.getsizeof(v) for k, v in budget.OBJECTS.items()),
        "abi_input": len(abi), "abi_rows": max(map(sys.getsizeof, abi.splitlines())),
        "stack_input": (root / "parent.su").stat().st_size,
        "abi_tables": max(map(sys.getsizeof, measured)), "status_copy": extent,
        "launcher_table": max(sys.getsizeof(row) // len(row) for row in lines),
        "executable_paths": max(len(os.fsencode(original / f)) + 1 for f in ("parent", "leaf")),
        "file_pages": os.sysconf("SC_PAGESIZE"),
        "object_table": max(sys.getsizeof(k) + sys.getsizeof(v) for k, v in measured.items()),
    }
    measured['case_list'] = (8, 8, case_shape(cases))
    sizes['case_header'] = sys.getsizeof([])
    sizes['proof_file'] = 131072 if (directory/'owner.proof').exists() else 0
    sizes['checkpoint_log'] = (directory/'first.error').stat().st_size if (directory/'first.error').exists() else 0
    # Parser scratch and simultaneous copies are reservations. They are
    # accounted at their full declared capacity even for early exit.
    for key in (k for k in budget.OBJECTS if budget.LAYERS[k]=='D'):
        width, slots, _ = budget.OBJECTS[key]
        measured[key] = (width, width, slots)
    for key, count in sizes.items():
        if budget.LAYERS[key]!='D':
            measured[key] = (1, 1, count)
    require(len(measured) + 1 <= 176, "measurement rows")
    require(set(measured) == budget.OBJECTS.keys() - {"object_log"}, "object coverage")
    for key,item in measured.items():
        budget.check_object(key,*item)
    return measured


def physical(root, folder, pre):
    original=Path(pre['cwd']).parent
    cases=[str(v) for v in pre['cases']]
    _,_,size=argv(original,pre['mode'],pre['fault'],pre['generation'])
    return account(root,folder,budget.check_abi(root),size,cases,original,folder/'pending')


def check_objects(root, folder, pre):
    expected=physical(root,folder,pre)
    actual={}
    for line in budget.bounded(folder/'objects.tsv',16384).decode('ascii').splitlines():
        name,width,align,count=line.split('\t')
        require(name not in actual and name in expected,'object key '+name)
        actual[name]=(int(width),int(align),int(count))
        require(actual[name]==expected[name], 'object '+name)
    require(actual.keys()==expected.keys(),'object coverage')
    budget.check_object('object_log',1,1,len(folder.files['objects.tsv']))


def build(root):
    binding=read(root/'binding.json')
    require(binding['contract']==budget.CONTRACT_SHA and binding['target']=='aarch64-apple-darwin','target')
    require(all(re.fullmatch(r'[0-9a-f]{40}',binding[key]) for key in ('candidate','tree')),'version')
    require(binding['lock']=='514a1f6ceb87afb61085d30c60a78f433238c0b534d7e6b5202a3d1ff1be23df'
            and binding['rust'].startswith('rustc 1.100.1') and '21.0.0' in binding['clang'],'toolchain')
    names={'binding.json','names.json','images.json','capacity.csv','physical.csv','edges.csv',*binding['files']}
    names.update(probe+'.log' for probe in binding['logs'])
    require(len(names)<=32,'build manifest')
    result={}
    for name in sorted(names):
        require(Path(name).name==name,'build path')
        file=root/name
        identity=regular(file)
        result[name]=[identity[2],digest(file)]
        require(identity==regular(file),'build changed')
    require(len({result[k][1] for k in ('parent','leaf','gpu-tests')})==3,'program alias')
    return result


def context(pre):
    return sha(encode(pre)).encode('ascii')


def validate(root,folder,start,received,original):
    pre=read(folder/'pending',8192)
    receipt=read(folder/'receipt.json',4096)
    fault,mode,generation=receipt['name'],receipt['mode'],receipt['generation']
    branch=budget.BRANCHES[fault,mode]
    require(folder.name==f'{generation:03}-{fault}-{mode}' and pre['cwd']==str(original/folder.name),'RUN identity')
    require(set(pre)==set('batch binding generation cwd disk registry_disk files fault mode cases P_env widths start_ns P T env same_volume'.split()),'seal fields')
    require(set(receipt)==set('pid status end_ns name mode generation'.split()),'receipt fields')
    require(pre['cases'][generation-1]==fault+'/'+mode and (pre['fault'],pre['mode'],pre['generation'])==(fault,mode,generation),'launch identity')
    args,vectors,_=argv(original,mode,fault,generation)
    require(all(pre[k]==v for k,v in vectors.items()) and pre['P_env']=='' and pre['widths']==[6,7,4], 'role/argv/env')
    require(pre==start['launch'] and folder.files['source.id']==context(pre),'launch source')
    require(receipt==received['receipt'] and received['start']==sha(encode(start)),'external receipt')
    require(pre['start_ns']<=receipt['end_ns'] and pre['disk']>=budget.DISK+pre['same_volume']*budget.REGISTRY_DISK and pre['registry_disk']>=budget.REGISTRY_DISK,'preflight')
    require(start['build']==build(root) and pre['binding']==start['build']['binding.json'][1], 'build anchor')
    require(pre['files']==read(root/'images.json')=={str(original/n):start['build'][n][1] for n in ('parent','leaf')},'image identity')
    role=rows(folder/'parent.log')[1]
    attempted={'exec':'/nonexistent-c16-leaf','dup':'dup2'}.get(fault,args[1])
    require(role==dict(role='P',argc='5',env='0',run=str(generation),target=args[1],attempted=attempted), 'actual role')
    require(('owner.proof' in folder.files)==(branch['proof']!='forbidden'),'proof applicability')
    require(('owner.state' in folder.files)==(branch['handshake']!='absent'),'handshake applicability')
    verify(folder,receipt['status'],receipt['pid'],fault,mode,generation)
    check_objects(root,folder,pre)
    require(branch['expected'] in TERMINALS,'non-closable')
    return branch['expected']


CASES = [f'{fault}/{mode}' for fault in FAULTS for mode in MODES]


def record(path, limit=16384):
    body,_=capture(path,limit)
    obj=parse(body)
    require(body==encode(obj),'registry encoding')
    return obj


def chain(root, registry, through, original):
    previous=None
    batch=record(registry/'batch')
    require(batch['root']==str(original) and registry.resolve()==registry and root.resolve()==root
            and root!=registry and not registry.is_relative_to(root) and not root.is_relative_to(registry), 'registry root')
    require(re.fullmatch('[0-9a-f]{32}',batch['id']) and batch['authority'] in ('audit','task','challenge'), 'batch id')
    require(len(batch['cases'])<=42 and 0<=through<=len(batch['cases']), 'generation range')
    for i in range(1,through+1):
        prefix=registry/f'{i:03}'
        start=record(prefix.with_suffix('.start'))
        receive=record(prefix.with_suffix('.receive'),32768)
        done=record(prefix.with_suffix('.done'))
        fault,mode=batch['cases'][i-1].split('/')
        name=f'{i:03}-{fault}-{mode}'
        directory=root/name
        result=budget.BRANCHES[fault,mode]['expected']
        require(start['previous']==previous and start['batch']==batch['id'] and start['launch']['batch']==batch['id']
                and start['launch']['generation']==i and start['launch']['cases']==batch['cases']
                and receive['start']==sha(encode(start)), 'prefix order')
        require(result in TERMINALS and {p.name for p in directory.iterdir()} & POST ==
                {result,'decision.json','difference.json'}, 'terminal conflict')
        require(directory.resolve()==directory and not (registry/f'{i:03}.hold').exists(), 'frozen')
        require(record(directory/result,8192)==start['launch'],'terminal seal')
        require(start['build']==batch['build'] and start['launch']['cwd']==str(original/name), 'prefix build')
        _,manifest,ids=snapshot(directory,directory/result)
        require(manifest==receive['manifest'], 'prefix source changed')
        if original==root:
            require(receive['identity']=={k:list(v) for k,v in ids.items()}, 'prefix replacement')
        decision={'receive':sha(encode(receive)),'result':result,'generation':i}
        require(record(directory/'decision.json')==decision and record(directory/'difference.json')=={'first':None},'decision')
        require(done=={'batch':batch['id'],'decision':sha(encode(decision)),'generation':i,
                       'seal':sha(encode(start['launch'])),'result':result,'previous':previous},'completion')
        previous=sha(encode(done))
    return batch,previous


def judge(root,directory,registry,seal,original,controlled=False):
    number=int(directory.name.split('-',1)[0])
    batch,previous=chain(root,registry,number-1,original)
    pre=record(registry/f'{number:03}.start')
    receive=record(registry/f'{number:03}.receive',32768)
    require(pre['batch']==batch['id']==pre['launch']['batch'] and pre['previous']==previous and
            pre['launch']['generation']==number and pre['launch']['cases']==batch['cases'],'wrong startup generation')
    require(pre['build']==batch['build'] and pre['launch']['cwd']==str(original/directory.name),'batch build')
    require(controlled == (batch['authority']=='challenge'),'anchor authority')
    require(directory==root/pre['launch']['cwd'].split('/')[-1] and seal in (root/'pending',directory/'accepted',directory/'rejected-closed'), 'directory')
    image,manifest,identities=snapshot(directory,seal)
    require(receive['manifest']==manifest,'receipt content')
    if not controlled and original==root:
        require(receive['identity']=={k:list(v) for k,v in identities.items()}, 'received file identity')
    result=validate(root,image,pre,receive,original)
    require(record(registry/f'{number:03}.start')==pre and record(registry/f'{number:03}.receive',32768)==receive, 'registry change')
    return result,receive,identities
