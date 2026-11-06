#!/usr/bin/env python3
"""Package observed production bytes; never synthesize tensors or replay math."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import tarfile

HERE = Path(__file__).resolve().parent
PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
CAP = 8 << 20


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, cap=CAP):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > cap:
        raise ValueError('missing, linked or oversized evidence: ' + str(path))
    data = path.read_bytes()
    if len(data) > cap:
        raise ValueError('file grew beyond budget')
    return data


def safe(root, rel):
    parts = Path(rel).parts
    if not parts or any(p in ('..', '.') for p in parts) or Path(rel).is_absolute() or '\\' in rel:
        raise ValueError('unsafe relative path')
    p = root
    for part in parts:
        p = p / part
        if p.is_symlink():
            raise ValueError('linked evidence path')
    return p


def npy(data):
    if len(data) < 10 or data[:8] != b'\x93NUMPY\x01\x00':
        raise ValueError('unexpected production NPY version')
    length = struct.unpack('<H', data[8:10])[0]
    if length > len(data)-10: raise ValueError('truncated NPY header')
    header = ast.literal_eval(data[10:10+length].decode('ascii').strip())
    if set(header) != {'descr', 'fortran_order', 'shape'} or header['fortran_order']:
        raise ValueError('unexpected NPY layout')
    types = {'<f4': 'f32', '<i4': 'i32', '<u4': 'u32'}
    if header['descr'] not in types:
        raise ValueError('non-FP32 profile checkpoint storage')
    return types[header['descr']], list(header['shape']), data[10+length:]


def package(source, out):
    source = source.resolve(strict=True)
    out = out.resolve()
    if out.is_relative_to(HERE.parents[1]) or out.is_relative_to(source):
        raise ValueError('output must be external to workspace and capture')
    evidence_bytes = read(source / 'evidence.json')
    evidence = json.loads(evidence_bytes)
    if evidence['reference_commit'] != PIN or len(evidence['runs']) != 3:
        raise ValueError('wrong build evidence profile')
    if evidence['observer'] != {'bytes': len(read(HERE/'observer.cpp')), 'sha256': sha(read(HERE/'observer.cpp'))}:
        raise ValueError('stale observer source')
    if evidence['generator']['sha256'] != sha(read(HERE/'build.py')):
        raise ValueError('stale builder')
    inputs = {p.relative_to(source/'input').as_posix(): {'bytes':len(read(p)), 'sha256':sha(read(p))}
              for p in sorted((source/'input').rglob('*')) if p.is_file()}
    if inputs != evidence['inputs']: raise ValueError('capture input identity differs')
    out.mkdir(mode=0o700, exist_ok=False)
    blob, runs, comparison = bytearray(), [], {}
    def segment(name, dtype, units, shape, data):
        if dtype not in ('f32','i32','u32') or not shape or len(shape) > 4:
            raise ValueError('unsupported tensor type/rank')
        count = 1
        for d in shape:
            if not isinstance(d,int) or not 0 < d <= 262144 or count > 262144//d:
                raise ValueError('tensor shape budget exceeded')
            count *= d
        if len(data) != count*4 or len(blob)+len(data) > 4<<20:
            raise ValueError('tensor byte budget/length mismatch')
        if dtype == 'f32' and not all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',data)):
            raise ValueError('nonfinite normal production tensor: '+name)
        stride, stride_at = [], 4
        for d in reversed(shape):
            stride.insert(0,stride_at);stride_at*=d
        result = dict(name=name,dtype=dtype,endian='little',shape=shape,stride_bytes=stride,
                      units=units,offset=len(blob),bytes=len(data),sha256=sha(data))
        blob.extend(data)
        return result
    for original in evidence['runs']:
        run_id = original['id']; root = safe(source,run_id)
        raw = read(root/'capture.json',512<<10)
        if original['capture'] != {'bytes':len(raw),'sha256':sha(raw)}:
            raise ValueError('raw capture identity differs')
        capture = json.loads(raw)
        if capture['schema'] != 'spirula.production-stage.raw.v1' or capture['seed'] != original['seed']:
            raise ValueError('wrong raw profile')
        records = []
        for row in capture['records']:
            tensors=[]
            for t in row['tensors']:
                data=read(safe(root,t['path']),256<<10)
                if len(data)!=t['bytes']:
                    raise ValueError('raw tensor bytes mismatch')
                tensors.append(segment(t['name'],t['dtype'],t['units'],t['shape'],data))
                comparison[(run_id,row['ordinal'],t['name'])]=(t['dtype'],data)
            records.append({key:row[key] for key in ('ordinal','step','stage','valid_count','capacity','num_sh')} |
                           {'tensors':tensors,'losses':row.get('losses',{})})
        checkpoint=[]
        tar_path = root/'session/step-000000006.ckpt/state.tar'
        tar_bytes = read(tar_path,2<<20)
        with tarfile.open(tar_path) as archive:
            members=archive.getmembers()
            if len(members)>64 or sum(m.size for m in members)>2<<20 or any(not m.isfile() for m in members):
                raise ValueError('checkpoint inventory budget/type')
            seen=set()
            for m in members:
                if m.name in seen or Path(m.name).name!=m.name:
                    raise ValueError('duplicate/unsafe checkpoint member')
                seen.add(m.name)
                data=archive.extractfile(m).read()
                if m.name=='state.json':
                    (out/(run_id+'-state.json')).write_bytes(data)
                elif m.name.endswith('.npy'):
                    dtype,shape,data=npy(data)
                    name=m.name[:-4]
                    checkpoint.append(segment(name,dtype,'production-checkpoint-slot',shape,data))
                    comparison[(run_id,32,name)]=(dtype,data)
                else:
                    raise ValueError('unknown checkpoint member')
        setup=json.loads(read(root/'sampler-setup.json',4096))
        run=dict(id=run_id,seed=original['seed'],seed_before=setup['seed_before'],cache_mode=setup['cache_mode'],
                 train_batch_size=setup['train_batch_size'],records=records,
                 raw_capture_sha256=sha(raw),raw_tar_sha256=sha(tar_bytes),
                 checkpoint=dict(state_file=run_id+'-state.json',tensors=checkpoint))
        runs.append(run)
        for name in ('recipe.json','effective-config.json','source-count.json'):
            data=read(root/name,32<<10)
            if (out/name).exists():
                if (out/name).read_bytes()!=data: raise ValueError('run inputs/config differ')
            else: (out/name).write_bytes(data)
    if [r['id'] for r in runs]!=['seed42-a','seed42-b','seed7']:
        raise ValueError('unexpected run order')
    reports=[]
    for (run,ordinal,name),(dtype,a) in comparison.items():
        if run!='seed42-a': continue
        other_dtype,b=comparison[('seed42-b',ordinal,name)]
        if dtype!=other_dtype or len(a)!=len(b): raise ValueError('repeat layouts differ')
        values_a=[x[0] for x in struct.iter_unpack('<'+{'f32':'f','i32':'i','u32':'I'}[dtype],a)]
        values_b=[x[0] for x in struct.iter_unpack('<'+{'f32':'f','i32':'i','u32':'I'}[dtype],b)]
        different=[i for i,(x,y) in enumerate(zip(values_a,values_b)) if x!=y]
        reports.append(dict(ordinal=ordinal,name=name,changed_elements=len(different),
                            first_difference=different[0] if different else None,
                            max_abs=max(abs(x-y) for x,y in zip(values_a,values_b))))
    (out/'repeat.json').write_text(json.dumps({'a':'seed42-a','b':'seed42-b','channels':reports},separators=(',',':'),allow_nan=False)+'\n')
    (out/'tensors.bin').write_bytes(blob)
    shutil.copytree(source/'input',out/'input')
    files=[]
    for p in sorted(out.rglob('*')):
        if p.is_file():
            data=read(p);files.append(dict(path=p.relative_to(out).as_posix(),bytes=len(data),sha256=sha(data)))
    manifest=dict(schema='spirula.production-stage.v1',version=1,reference_commit=PIN,
                  profile='TrainerSession-3dgs-FP32-nonfused-CPU-B1-growth',
                  origins=dict(build_evidence_sha256=sha(evidence_bytes),base_receipt=evidence['base_receipt'],
                               observer_sha256=sha(read(HERE/'observer.cpp')),builder_sha256=sha(read(HERE/'build.py')),
                               repackager_sha256=sha(read(Path(__file__)))),
                  recipe='recipe.json',effective_config='effective-config.json',source_count=4,
                  blob='tensors.bin',repeat='repeat.json',files=files,runs=runs)
    (out/'manifest.json').write_text(json.dumps(manifest,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps({'out':str(out),'blob_bytes':len(blob),'manifest_bytes':(out/'manifest.json').stat().st_size,'records':sum(len(r['records']) for r in runs),'segments':sum(len(r['tensors']) for run in runs for r in run['records'])+sum(len(run['checkpoint']['tensors']) for run in runs)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    package(args.capture,args.out)


if __name__=='__main__': main()
