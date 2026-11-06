#!/usr/bin/env python3
"""Observe original production LAS growth draws and original sampler probes."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
spec=importlib.util.spec_from_file_location('stage',HERE.parent/'native-production-stage-golden/build.py')
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
reference=stage.reference

def build(base,root):
    base=base.resolve(strict=True);root=root.resolve()
    if root.is_relative_to(WORKSPACE) or root.is_relative_to(base):
        raise ValueError('output must be external to workspace and base')
    admitted=reference.check_receipt(base);receipt=reference.fingerprint(base/'receipt.json')
    root.mkdir(mode=0o700,exist_ok=False)
    build_dir=base/'source/build';database=reference.read_json(build_dir/'compile_commands.json')
    link=admitted['production_link'].copy();commands=[];replacements=[]
    specs=[('engine/'+name,defs,None) for name,defs in stage.REPLACEMENTS.items()]
    specs.append(('backend/vulkan/kernels/Densify',{},HERE/'backend.cpp'))
    for name,defs,wrapper in specs:
        entry=next(e for e in database if e['file'].endswith('/'+name+'.cpp'))
        original='CMakeFiles/'+('ss_backend_vulkan' if wrapper else 'csrc_portable')+'.dir/src/'+name+'.cpp.o'
        if not wrapper and link.count(original)!=1:raise ValueError('ambiguous production object')
        if wrapper:
            control=root/'original-control.o'
            reference.run(stage.compile_args(entry,entry['file'],control,{}),root/'original-control.log',cwd=build_dir,commands=commands)
            if reference.fingerprint(control)!=reference.fingerprint(build_dir/original):
                raise ValueError('recompiled original object differs')
        obj=root/(name.replace('/','-')+'.o')
        reference.run(stage.compile_args(entry,wrapper or entry['file'],obj,defs),root/(name.replace('/','-')+'.log'),cwd=build_dir,commands=commands)
        if wrapper:
            if link.count('libss_backend_vulkan.a')!=1:raise ValueError('ambiguous backend archive')
            link.insert(link.index('libss_backend_vulkan.a'),str(obj))
        else:link[link.index(original)]=str(obj)
        replacements.append(dict(translation_unit='src/'+name+'.cpp',definitions=defs,original=reference.fingerprint(build_dir/original),observed=reference.fingerprint(obj)))
    main=next(e for e in database if e['file'].endswith('/app/Main.cpp'))
    reference.run(stage.compile_args(main,HERE/'observer.cpp',root/'observer.o',{}),root/'observer.compile.log',cwd=build_dir,commands=commands)
    old='CMakeFiles/spirula.dir/src/app/Main.cpp.o'
    if link.count(old)!=1:raise ValueError('ambiguous production entry')
    link[link.index(old)]=str(root/'observer.o');link[link.index('-o')+1]=str(root/'observer')
    reference.run(link,root/'link.log',cwd=build_dir,commands=commands)
    shutil.copytree(WORKSPACE/'fixtures/oracle/production-stage-v1/input',root/'input')
    runs=[]
    for name,seed in [('seed42-a',42),('seed42-b',42),('seed7',7)]:
        out=root/name;out.mkdir(mode=0o700)
        argv=[str(root/'observer'),str(root/'input'),str(out),str(seed)]
        with (root/(name+'.log')).open('xb') as log:
            subprocess.run(argv,cwd=root,env=reference.clean_env(),stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
        runs.append(dict(id=name,seed=seed,argv=argv,files={p:reference.fingerprint(out/p) for p in ['capture.json','sampling.json','sampler-setup.json','recipe.json','effective-config.json','source-count.json']}))
    reference.check_receipt(base)
    if reference.fingerprint(base/'receipt.json')!=receipt:raise ValueError('base receipt changed')
    sources={str(p.relative_to(WORKSPACE)):reference.fingerprint(p) for p in [HERE/'observer.cpp',HERE/'backend.cpp',HERE/'build.py',HERE.parent/'native-production-stage-golden/observer.cpp',HERE.parent/'native-production-stage-golden/build.py']}
    inputs={p.relative_to(root/'input').as_posix():reference.fingerprint(p) for p in sorted((root/'input').rglob('*')) if p.is_file()}
    reference.save_json(root/'evidence.json',dict(schema='spirula.refinement-sampling-build.v1',reference_commit=reference.PIN,base_receipt=receipt,sources=sources,inputs=inputs,commands=commands,replacements=replacements,control=reference.fingerprint(root/'original-control.o'),binary=reference.fingerprint(root/'observer'),runs=runs))
    print(json.dumps(dict(root=str(root),runs=len(runs))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if sys.platform!='darwin':parser.error('admitted profile requires macOS')
    build(args.base,args.root)
