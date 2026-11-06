#!/usr/bin/env python3
"""Preserve original sampling observations; never reconstruct random keys."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
CAP=256<<10

def read(path,cap=CAP):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>cap:
        raise ValueError('linked/missing/oversized evidence')
    raw=path.read_bytes()
    if len(raw)>cap:raise ValueError('evidence grew beyond budget')
    return raw

def identity(raw):return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def parse(raw):
    def pairs(rows):
        result={}
        for key,value in rows:
            if key in result:raise ValueError('duplicate JSON key')
            result[key]=value
        return result
    def invalid(token):raise ValueError('nonfinite token '+token)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)

def package(capture,out):
    capture=capture.resolve(strict=True);out=out.resolve()
    if out.is_relative_to(WORKSPACE) or out.is_relative_to(capture):
        raise ValueError('output must be external to workspace and capture')
    if out.exists():raise ValueError('existing output refused')
    raw=read(capture/'evidence.json');evidence=parse(raw)
    if evidence['schema']!='spirula.refinement-sampling-build.v1':raise ValueError('wrong evidence schema')
    sources=evidence['sources']
    for relative,expected in sources.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('unsafe source')
        if identity(read(WORKSPACE/relative))!=expected:raise ValueError('stale observed source')
    sources=sources|{str(Path(__file__).resolve().relative_to(WORKSPACE)):identity(read(Path(__file__)))}
    for relative,expected in evidence['inputs'].items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('unsafe input')
        if identity(read(capture/'input'/relative))!=expected or identity(read(WORKSPACE/'fixtures/oracle/production-stage-v1/input'/relative))!=expected:
            raise ValueError('input identity differs')
    if len(evidence['runs'])!=3:raise ValueError('wrong run count')
    runs=[]
    for i,run in enumerate(evidence['runs']):
        if run['id']!=['seed42-a','seed42-b','seed7'][i]:raise ValueError('wrong run order')
        root=capture/run['id']
        for name,expected in run['files'].items():
            if Path(name).name!=name or identity(read(root/name))!=expected:raise ValueError('raw run identity differs')
        for name in ['recipe.json','effective-config.json','source-count.json']:
            if read(root/name)!=read(WORKSPACE/'fixtures/oracle/production-stage-v1'/name):raise ValueError('stage profile differs')
        record=read(root/'sampling.json');parsed=parse(record)
        if parsed['sampler_seed']!=run['seed'] or len(parsed['records'])!=7:raise ValueError('incomplete sampling records')
        stage=parse(read(root/'capture.json'))
        committed=[r for r in stage['records'] if r['stage']=='committed']
        if len(stage['records'])!=32 or len(committed)!=6:raise ValueError('incomplete production trace')
        frames=[]
        for row in committed:
            tensor=row['tensors'][0];relative=tensor['path']
            if Path(relative).name!=relative or tensor['name']!='frame_slots' or tensor['dtype']!='i32' or tensor['shape']!=[1]:raise ValueError('frame slot layout')
            frames.append(struct.unpack('<i',read(root/relative,4))[0])
        runs.append(dict(id=run['id'],seed=run['seed'],setup=parse(read(root/'sampler-setup.json')),
                         raw=identity(record),record=record.decode('utf-8'),capture_sha256=run['files']['capture.json']['sha256'],
                         frames=frames,valid_counts=[r['valid_count'] for r in committed]))
    result=dict(schema='spirula.refinement-sampling.v1',version=1,reference_commit=evidence['reference_commit'],
                stage_manifest_sha256=identity(read(WORKSPACE/'fixtures/oracle/production-stage-v1/manifest.json',512<<10))['sha256'],
                sources=sources,origins=dict(build_evidence_sha256=identity(raw)['sha256'],base_receipt=evidence['base_receipt'],control=evidence['control']),runs=runs)
    output=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(output)>CAP:raise ValueError('packaged evidence exceeds budget')
    with out.open('xb') as stream:stream.write(output)
    print(json.dumps(dict(out=str(out),**identity(output))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();package(args.capture,args.out)
