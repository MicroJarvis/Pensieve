#!/usr/bin/env python3
"""Build production stage observers against the admitted fresh CMake profile.

Recompile four original TUs with exported-symbol renames only. All source bytes,
algorithms and EngineTrainStep orchestration remain original. The interposers
control only DataManagerConfig.seed and read stage boundaries. Offline only.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
spec = importlib.util.spec_from_file_location('reference_build', HERE.parent / 's00-oracle/reference_build.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
REPLACEMENTS = {
    'EngineDataManager': {'engine_setup_data_manager': 's00_real_setup', 'engine_train_step_managed': 's00_real_managed'},
    'EngineLoss': {'engine_compute_loss_backward': 's00_real_loss'},
    'EngineOptim': {'engine_optim_step': 's00_real_optim'},
    'EngineDensify': {'engine_densify_step': 's00_real_densify'},
}


def compile_args(entry, source, output, definitions):
    args = list(entry.get('arguments') or shlex.split(entry['command']))
    args[args.index('-c') + 1] = str(source)
    args[args.index('-o') + 1] = str(output)
    args[1:1] = ['-D' + key + '=' + value for key, value in definitions.items()]
    args += ['-MD', '-MF', str(output) + '.d', '-MT', str(output)]
    return args


def build(base, root):
    base, root = base.resolve(strict=True), root.resolve()
    if root.is_relative_to(WORKSPACE) or root.is_relative_to(base):
        raise ValueError('output must be external to workspace and base build')
    admitted = reference.check_receipt(base)
    receipt = reference.fingerprint(base / 'receipt.json')
    root.mkdir(mode=0o700, exist_ok=False)
    build_dir = base / 'source/build'
    database = reference.read_json(build_dir / 'compile_commands.json')
    link = admitted['production_link'].copy()
    commands, replacements = [], []
    for name, definitions in REPLACEMENTS.items():
        entry = next(e for e in database if e['file'].endswith('/engine/' + name + '.cpp'))
        original = 'CMakeFiles/csrc_portable.dir/src/engine/' + name + '.cpp.o'
        if link.count(original) != 1:
            raise ValueError('ambiguous production object: ' + name)
        obj = root / (name + '.o')
        args = compile_args(entry, entry['file'], obj, definitions)
        reference.run(args, root / (name + '.compile.log'), cwd=build_dir, commands=commands)
        link[link.index(original)] = str(obj)
        replacements.append({'translation_unit': 'src/engine/' + name + '.cpp', 'definitions': definitions,
                             'original_object': reference.fingerprint(build_dir / original),
                             'renamed_object': reference.fingerprint(obj)})
    observer = root / 'observer.cpp'
    shutil.copyfile(HERE / 'observer.cpp', observer)
    main = next(e for e in database if e['file'].endswith('/app/Main.cpp'))
    args = compile_args(main, observer, root / 'observer.o', {})
    reference.run(args, root / 'observer.compile.log', cwd=build_dir, commands=commands)
    original = 'CMakeFiles/spirula.dir/src/app/Main.cpp.o'
    if link.count(original) != 1:
        raise ValueError('ambiguous production main')
    link[link.index(original)] = str(root / 'observer.o')
    link[link.index('-o') + 1] = str(root / 'observer')
    reference.run(link, root / 'link.log', cwd=build_dir, commands=commands)
    shutil.copytree(WORKSPACE / 'fixtures/oracle/production-stage-v1/input', root / 'input')
    runs = []
    for name, seed in [('seed42-a', 42), ('seed42-b', 42), ('seed7', 7)]:
        out = root / name
        out.mkdir(mode=0o700)
        argv = [str(root / 'observer'), str(root / 'input'), str(out), str(seed)]
        with (root / (name + '.log')).open('xb') as log:
            subprocess.run(argv, cwd=root, env=reference.clean_env(), stdout=log, stderr=subprocess.STDOUT,
                           timeout=120, check=True)
        runs.append({'id': name, 'seed': seed, 'argv': argv,
                     'capture': reference.fingerprint(out / 'capture.json')})
    reference.check_receipt(base)
    if reference.fingerprint(base / 'receipt.json') != receipt:
        raise ValueError('base receipt changed')
    evidence = {'schema': 'spirula.production-stage-build.v1', 'reference_commit': reference.PIN,
                'base_receipt': receipt, 'replacements': replacements, 'commands': commands,
                'observer': reference.fingerprint(observer), 'generator': reference.fingerprint(Path(__file__)),
                'binary': reference.fingerprint(root / 'observer'),
                'inputs': {p.relative_to(root / 'input').as_posix(): reference.fingerprint(p)
                           for p in sorted((root / 'input').rglob('*')) if p.is_file()},
                'runs': runs}
    reference.save_json(root / 'evidence.json', evidence)
    print(json.dumps({'root': str(root), 'runs': len(runs)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('this admitted profile requires macOS')
    build(args.base, args.root)


if __name__ == '__main__':
    main()
