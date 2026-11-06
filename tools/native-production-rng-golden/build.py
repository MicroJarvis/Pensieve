#!/usr/bin/env python3
"""Read-only production DataManager state at the admitted session boundaries."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

stage = load('stage', HERE.parent/'native-production-stage-golden/build.py')
reference = stage.reference

def build(base, root):
    base, root = base.resolve(strict=True), root.resolve()
    if root.is_relative_to(WORKSPACE) or root.is_relative_to(base):
        raise ValueError('output must be external to workspace and base')
    admitted = reference.check_receipt(base)
    receipt = reference.fingerprint(base/'receipt.json')
    root.mkdir(mode=0o700, exist_ok=False)
    build_dir = base/'source/build'
    database = reference.read_json(build_dir/'compile_commands.json')
    link = admitted['production_link'].copy()
    commands, replacements = [], []
    specs = [('engine/'+name, defs) for name, defs in stage.REPLACEMENTS.items()]
    specs.append(('data/DataManager', {}))
    for name, definitions in specs:
        entry = next(e for e in database if e['file'].endswith('/'+name+'.cpp'))
        original = 'CMakeFiles/csrc_portable.dir/src/'+name+'.cpp.o'
        if link.count(original) != 1: raise ValueError('ambiguous production object')
        source = entry['file']
        if name == 'data/DataManager':
            control=[]
            for label, extra in [('normal',[]),('access',['-fno-access-control'])]:
                control_obj=root/('control-'+label+'.o')
                control_args=stage.compile_args(entry,entry['file'],control_obj,{})+extra
                reference.run(control_args,root/('control-'+label+'.log'),cwd=build_dir,commands=commands)
                control.append(reference.fingerprint(control_obj))
            if control[0]!=control[1]: raise ValueError('access-control flag changed original object bytes')
            access_control=dict(normal=control[0],access=control[1])
            source = root/'data_manager.cpp'
            shutil.copyfile(HERE/'data_manager.cpp', source)
        obj = root/(name.replace('/','-')+'.o')
        args = stage.compile_args(entry, source, obj, definitions)
        if name == 'data/DataManager': args += ['-fno-access-control']
        reference.run(args, root/(name.replace('/','-')+'.compile.log'), cwd=build_dir, commands=commands)
        link[link.index(original)] = str(obj)
        replacements.append(dict(translation_unit='src/'+name+'.cpp',definitions=definitions,
                                 original_object=reference.fingerprint(build_dir/original),
                                 observed_object=reference.fingerprint(obj)))
    # Compile from the checked-in entry so the relative stage-observer include
    # resolves without copying/replacing its source. Its complete depfile stays.
    main = next(e for e in database if e['file'].endswith('/app/Main.cpp'))
    args = stage.compile_args(main, HERE/'observer.cpp', root/'observer.o', {})
    reference.run(args, root/'observer.compile.log', cwd=build_dir, commands=commands)
    old = 'CMakeFiles/spirula.dir/src/app/Main.cpp.o'
    if link.count(old) != 1: raise ValueError('ambiguous production main')
    link[link.index(old)] = str(root/'observer.o')
    link[link.index('-o')+1] = str(root/'observer')
    reference.run(link, root/'link.log', cwd=build_dir, commands=commands)
    shutil.copytree(WORKSPACE/'fixtures/oracle/production-stage-v1/input', root/'input')
    runs=[]
    for name, seed in [('seed42-a',42),('seed42-b',42),('seed7',7)]:
        out = root/name;out.mkdir(mode=0o700)
        argv=[str(root/'observer'),str(root/'input'),str(out),str(seed)]
        with (root/(name+'.log')).open('xb') as log:
            subprocess.run(argv,cwd=root,env=reference.clean_env(),stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
        paths=['capture.json','sampler-setup.json']+[f'{boundary}-{step}-rng.json' for step in range(6) for boundary in ('before','after')]
        runs.append(dict(id=name,seed=seed,argv=argv,files={p:reference.fingerprint(out/p) for p in paths}))
    reference.check_receipt(base)
    if reference.fingerprint(base/'receipt.json') != receipt: raise ValueError('base receipt changed')
    sources={str(p.relative_to(WORKSPACE)):reference.fingerprint(p) for p in [
        HERE/'observer.cpp',HERE/'data_manager.cpp',HERE/'build.py',
        HERE.parent/'native-production-stage-golden/observer.cpp',HERE.parent/'native-production-stage-golden/build.py']}
    evidence=dict(schema='spirula.production-rng-build.v1',reference_commit=reference.PIN,base_receipt=receipt,
                  sources=sources,access_control=access_control,replacements=replacements,commands=commands,binary=reference.fingerprint(root/'observer'),
                  input_files={p.relative_to(root/'input').as_posix():reference.fingerprint(p) for p in sorted((root/'input').rglob('*')) if p.is_file()},runs=runs)
    reference.save_json(root/'evidence.json', evidence)
    print(json.dumps(dict(root=str(root),runs=len(runs))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if sys.platform!='darwin':parser.error('admitted profile requires macOS')
    build(args.base,args.root)

if __name__=='__main__': main()
