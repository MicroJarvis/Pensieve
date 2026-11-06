#!/usr/bin/env python3
"""Package actual production sampler state; no RNG or schedule reconstruction."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
CAP=512<<10
PIN='9a24f09927944a795e7ba1bd8243a625bf419479'

def read(path,cap=CAP):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>cap: raise ValueError('linked/missing/oversized evidence')
    raw=path.read_bytes()
    if len(raw)>cap: raise ValueError('evidence grew beyond budget')
    return raw

def identity(raw):return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def parse(raw):
    def object_pairs(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('duplicate JSON key')
            result[key]=value
        return result
    def invalid(token):raise ValueError('nonfinite JSON token: '+token)
    return json.loads(raw,object_pairs_hook=object_pairs,parse_constant=invalid)

def package(capture,out):
    capture=capture.resolve(strict=True);out=out.resolve()
    if out.is_relative_to(WORKSPACE) or out.is_relative_to(capture): raise ValueError('output must be external to workspace and capture')
    if out.exists(): raise ValueError('existing output refused')
    evidence_raw=read(capture/'evidence.json');evidence=parse(evidence_raw)
    if evidence['schema']!='spirula.production-rng-build.v1' or evidence['reference_commit']!=PIN:raise ValueError('wrong production evidence')
    sources=evidence['sources']
    for relative,expected in sources.items():
        path=Path(relative)
        if path.is_absolute() or '..' in path.parts:raise ValueError('unsafe source path')
        if identity(read(WORKSPACE/path))!=expected:raise ValueError('stale observed source')
    for relative,expected in evidence['input_files'].items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('unsafe input path')
        if identity(read(capture/'input'/relative))!=expected:raise ValueError('stale capture input')
        if identity(read(WORKSPACE/'fixtures/oracle/production-stage-v1/input'/relative))!=expected:raise ValueError('stage input differs')
    if len(evidence['runs'])!=3:raise ValueError('wrong run count')
    if evidence['access_control']['normal']!=evidence['access_control']['access']:raise ValueError('access-control flag changed original object')
    runs=[]
    for index,run in enumerate(evidence['runs']):
        if run['id']!=['seed42-a','seed42-b','seed7'][index]:raise ValueError('unexpected run id')
        root=capture/run['id']
        for relative,expected in run['files'].items():
            if identity(read(root/relative))!=expected:raise ValueError('raw run identity differs')
        for name in ['recipe.json','effective-config.json','source-count.json']:
            if read(root/name)!=read(WORKSPACE/'fixtures/oracle/production-stage-v1'/name):raise ValueError('production session profile differs')
        setup=parse(read(root/'sampler-setup.json'))
        if setup['seed_after']!=run['seed']:raise ValueError('seed control differs')
        raw_capture=parse(read(root/'capture.json'))
        committed=[r for r in raw_capture['records'] if r['stage']=='committed']
        if len(raw_capture['records'])!=32 or len(committed)!=6:raise ValueError('wrong stage profile')
        frames=[]
        for row in committed:
            tensor=row['tensors'][0]
            relative=tensor['path']
            if Path(relative).name!=relative or tensor['name']!='frame_slots' or tensor['dtype']!='i32' or tensor['shape']!=[1]:raise ValueError('frame slot layout')
            frames.append(struct.unpack('<i',read(root/relative,4))[0])
        snapshots=[]
        for step in range(6):
            for boundary in ('before','after'):
                relative=f'{boundary}-{step}-rng.json'
                raw=read(root/relative,16<<10)
                snapshots.append(dict(raw=identity(raw),record=raw.decode('utf-8')))
        runs.append(dict(id=run['id'],seed=run['seed'],setup=setup,
                         raw_capture_sha256=run['files']['capture.json']['sha256'],frames=frames,snapshots=snapshots))
    result=dict(schema='spirula.production-rng.v1',version=1,reference_commit=PIN,
                profile='TrainerSession-3dgs-FP32-nonfused-CPU-B1-growth',
                stage_manifest_sha256=identity(read(WORKSPACE/'fixtures/oracle/production-stage-v1/manifest.json'))['sha256'],
                sources=sources|{str(Path(__file__).resolve().relative_to(WORKSPACE)):identity(read(Path(__file__)))},
                origins=dict(build_evidence_sha256=identity(evidence_raw)['sha256'],base_receipt=evidence['base_receipt'],access_control=evidence['access_control']),runs=runs)
    raw=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(raw)>CAP:raise ValueError('packaged RNG budget')
    with out.open('xb') as stream:stream.write(raw)
    print(json.dumps(dict(out=str(out),**identity(raw))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();package(args.capture,args.out)

if __name__=='__main__':main()
