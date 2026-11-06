#!/usr/bin/env python3
"""Link a session-resolution observer to an admitted fresh production CMake build.

The base receipt is checked before/after; its source, build and binaries remain
read-only. Each invocation needs an absent external --root. No Rust test invokes
this tooling. Captured defaults/decisions come only from production APIs.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
spec = importlib.util.spec_from_file_location('reference_build', HERE.parent / 's00-oracle/reference_build.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def build(base, out):
    base = base.resolve(strict=True)
    out = out.resolve()
    if out.is_relative_to(WORKSPACE) or out.is_relative_to(base):
        raise ValueError('observer root must be outside workspace and base receipt')
    admitted = reference.check_receipt(base)
    receipt_before = reference.fingerprint(base / 'receipt.json')
    out.mkdir(mode=0o700, exist_ok=False)
    source = out / 'observer.cpp'
    with source.open('xb') as target:
        target.write((HERE / 'main.cpp').read_bytes())
    build_dir = base / 'source/build'
    database = reference.read_json(build_dir / 'compile_commands.json')
    main = next(c for c in database if c['file'].endswith('/app/Main.cpp'))
    compile_command = main.get('arguments') or shlex.split(main['command'])
    compile_command[compile_command.index('-c') + 1] = str(source)
    compile_command[compile_command.index('-o') + 1] = str(out / 'observer.o')
    compile_command += ['-MD', '-MF', str(out / 'observer.d'), '-MT', 'observer']
    commands = []
    reference.run(compile_command, out / 'compile.log', cwd=build_dir, commands=commands)
    link = admitted['production_link'].copy()
    main_object = 'CMakeFiles/spirula.dir/src/app/Main.cpp.o'
    if link.count(main_object) != 1:
        raise ValueError('production main substitution is ambiguous')
    link[link.index(main_object)] = str(out / 'observer.o')
    link[link.index('-o') + 1] = str(out / 'observer')
    reference.run(link, out / 'link.log', cwd=build_dir, commands=commands)
    # Bounded raw capture; failure preserves the exclusively created artifact.
    with (out / 'stderr.log').open('xb') as error_stream:
        process = subprocess.Popen([str(out / 'observer')], cwd=out,
                                   env=reference.clean_env(), stdout=subprocess.PIPE,
                                   stderr=error_stream)
        try:
            raw = process.stdout.read((1 << 20) + 1)
            if len(raw) > 1 << 20:
                raise ValueError('observer output exceeds 1 MiB')
            if process.wait(timeout=30) != 0:
                raise ValueError('observer failed')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
    with (out / 'capture.json').open('xb') as target:
        target.write(raw)
    capture = json.loads(raw)
    if capture.get('schema') != 'spirula.reference-session-resolution.v1' or len(capture.get('cases', [])) != 91:
        raise ValueError('unexpected session-resolution observation profile')
    reference.check_receipt(base)
    if reference.fingerprint(base / 'receipt.json') != receipt_before:
        raise ValueError('base receipt changed')
    files = {p.name: reference.fingerprint(p) for p in out.iterdir() if p.is_file()}
    trainer_objects = [item for item in admitted['production_link'] if item.endswith('/TrainerCore.cpp.o')]
    if len(trainer_objects) != 1:
        raise ValueError('production TrainerCore object is ambiguous')
    provenance = {
        'reference_commit': reference.PIN,
        'profile': 'production Vulkan host TrainerSession::check_config resolution guards; Main.cpp.o substitution',
        'base_receipt': receipt_before,
        'reference_source_sha256': reference.fingerprint(base / 'source/src/app/TrainerCore.cpp')['sha256'],
        'observer_sha256': reference.fingerprint(source)['sha256'],
        'generator_sha256': reference.fingerprint(Path(__file__))['sha256'],
        'trainer_object': reference.fingerprint(build_dir / trainer_objects[0]),
        'binary': reference.fingerprint(out / 'observer'),
        'raw': reference.fingerprint(out / 'capture.json'),
        'compile_command': compile_command,
        'link_command': link,
    }
    # Portable fixture; absolute command paths belong only in external evidence.
    portable_provenance = {key: value for key, value in provenance.items()
                           if key not in ('compile_command', 'link_command')}
    fixture = {'schema': 'spirula.native-session-resolution.v1',
               'provenance': portable_provenance, 'capture': capture}
    reference.save_json(out / 'fixture.json', fixture)
    reference.save_json(out / 'evidence.json', {'base': str(base), 'root': str(out),
        'provenance': provenance, 'files': files, 'commands': commands})
    print(json.dumps({'root': str(out), 'fixture': reference.fingerprint(out / 'fixture.json'),
                      'cases': len(capture['cases'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('the admitted build profile is macOS only')
    build(args.base, args.root)


if __name__ == '__main__':
    main()
