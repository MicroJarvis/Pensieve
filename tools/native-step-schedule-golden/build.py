#!/usr/bin/env python3
"""Observe unmodified archived TrainerCore build_step_config / scheduled_lr."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def archive_source(repo, root, reuse):
    archive = subprocess.check_output(['git', '-C', str(repo), 'archive', PIN])
    (root / 'source.tar').write_bytes(archive)
    source = root / 'source'
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        members = tar.getmembers()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir()):
                raise RuntimeError('unexpected pinned archive entry: ' + m.name)
        if not reuse:
            if source.exists():
                raise RuntimeError('source exists; pass --reuse')
            source.mkdir()
            for m in members:
                target = source / m.name
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(tar.extractfile(m).read())
                    target.chmod(m.mode & 0o777)
        expected = {m.name for m in members if m.isfile()}
        actual = {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
        if expected != actual or any(p.is_symlink() for p in source.rglob('*')):
            raise RuntimeError('archived source tree contains missing/extra files or links')
        for m in members:
            if m.isfile() and (source / m.name).read_bytes() != tar.extractfile(m).read():
                raise RuntimeError('archived source differs from pin: ' + m.name)
    return source, hashlib.sha256(archive).hexdigest(), len(expected)


def compile_trainer(source, root, build):
    cc = json.loads((build / 'compile_commands.json').read_text())
    entry = next(c for c in cc if c['file'].endswith('/TrainerCore.cpp'))
    shared_source = Path(entry['file']).parents[2]  # .../source
    cmd = shlex.split(entry['command'])
    obj = root / 'TrainerCore.o'
    # Remap every source include/macro/prefix to our verified archive. Generated
    # headers stay read-only in the explicitly supplied build and are hashed.
    cmd = [tok.replace(str(shared_source), str(source)) for tok in cmd]
    for i, tok in enumerate(cmd):
        if tok == '-c':
            cmd[i + 1] = str(source / 'src/app/TrainerCore.cpp')
        if tok == '-o':
            cmd[i + 1] = str(obj)
    dep = root / 'trainer-dependencies.d'
    cmd += ['-ffunction-sections', '-fdata-sections', '-MMD', '-MF', str(dep)]
    log = root / 'trainer-compile.log'
    with log.open('w') as out:
        subprocess.run(cmd, cwd=entry['directory'], stdout=out, stderr=subprocess.STDOUT,
                       check=True)
    dependencies = dep.read_text().replace('\\\n', ' ').split(':', 1)[1].split()
    hashes = {}
    sdk = Path(subprocess.check_output(['xcrun', '--show-sdk-path'], text=True).strip()).resolve()
    for name in dependencies:
        path = Path(name)
        if not path.is_absolute():
            path = Path(entry['directory']) / path
        path = path.resolve(strict=True)
        if path.is_relative_to(source):
            label = '<source>/' + str(path.relative_to(source))
        elif path.is_relative_to(build):
            label = '<build>/' + str(path.relative_to(build))
        elif path.is_relative_to(sdk):
            label = '<sdk>/' + str(path.relative_to(sdk))
        else:
            raise RuntimeError('unbound non-system dependency: ' + str(path))
        hashes[label] = sha(path)
    if not any(n.startswith('<source>/') and n.endswith('TrainerCore.h') for n in hashes):
        raise RuntimeError('own archived TrainerCore.h not consumed')
    return obj, cmd, hashes


def link_observe(source, obj, root, build):
    binary = root / 'step-schedule-oracle'
    observe = root / 'observe.cpp'
    observe.write_text((HERE / 'main.cpp').read_text())
    cmd = ['c++', '-O3', '-std=gnu++17', '-DSS_BACKEND_VULKAN',
           '-I' + str(source / 'src'), '-I' + str(build),
           str(observe), str(obj), '-Wl,-dead_strip', '-o', str(binary)]
    log = root / 'observe-link.log'
    with log.open('w') as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
    return binary, observe, cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compile-build', type=Path, required=True,
                        help='read-only pinned CMake build providing compile_commands/generated headers')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('macOS required')
    build = args.compile_build.resolve(strict=True)
    root = args.root.resolve()
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve()
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        parser.error('root must be outside both repositories')
    root.mkdir(parents=True, exist_ok=args.reuse)
    source, archive_hash, count = archive_source(repo, root, args.reuse)
    compile_db_hash = sha(build / 'compile_commands.json')
    cache_hash = sha(build / 'CMakeCache.txt')
    obj, compile_cmd, dependencies = compile_trainer(source, root, build)
    binary, observe, link_cmd = link_observe(source, obj, root, build)
    raw = subprocess.check_output([str(binary)])
    capture = json.loads(raw)
    if archive_source(repo, root, True)[1:] != (archive_hash, count):
        raise RuntimeError('archive changed during observation')
    if compile_db_hash != sha(build / 'compile_commands.json') or cache_hash != sha(build / 'CMakeCache.txt'):
        raise RuntimeError('shared compile configuration changed during observation')
    paths = ['src/app/TrainerCore.cpp', 'src/app/TrainerCore.h',
             'src/config/TrainConfig.h', 'src/engine/EngineConfig.h']
    prov = {
        'reference_commit': PIN,
        'archive_sha256': archive_hash,
        'verified_archived_source_files': count,
        'source_sha256': {n: sha(source / n) for n in paths},
        'observer_sha256': sha(HERE / 'main.cpp'),
        'build_script_sha256': sha(Path(__file__)),
        'trainer_object_sha256': sha(obj),
        'binary_sha256': sha(binary),
        'shared_compile_commands_sha256': compile_db_hash,
        'cmake_cache_sha256': cache_hash,
        'compile_command': [t.replace(str(source), '<source>').replace(str(root), '<root>')
                            .replace(str(build), '<build>') for t in compile_cmd],
        'link_command': [t.replace(str(source), '<source>').replace(str(root), '<root>')
                         .replace(str(build), '<build>') for t in link_cmd],
        'non_system_dependencies_sha256': dependencies,
        'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
        'profile': (
            'exact TrainerCore.cpp via compile_commands + function/data sections; '
            'link observe with -dead_strip; call spirula::build_step_config / scheduled_lr; '
            'shared build used read-only for generated headers/flags only'
        ),
    }
    args.out.write_text(json.dumps({
        'schema': 'spirula.native_step_schedule.v1',
        'provenance': prov,
        'capture': capture,
    }, separators=(',', ':')) + '\n')
    print(json.dumps({'out': str(args.out), 'sha256': sha(args.out), 'cases': len(capture['cases'])}))


if __name__ == '__main__':
    main()
